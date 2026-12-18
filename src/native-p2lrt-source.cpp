#include "common/preferences.hpp"
#include "core/tracking_discovery.hpp"
#include "live2d/face_parameters.hpp"
#include "live2d/audio_tap.hpp"
#include "live2d/frame_inputs.hpp"
#include "live2d/p2l_gpu.hpp"
#include <p2l_runtime.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <optional>
#include <string_view>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <dlfcn.h>
#include <fstream>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
using Choices=std::vector<std::pair<std::string,std::string>>;
constexpr std::array<const char*,4> gesture_names={"Greet","Bow","Cheer","Dance"};
constexpr std::array<const char*,4> gesture_actions={"gesture.greet","gesture.bow","gesture.cheer","gesture.dance"};
constexpr std::array<const char*,4> gesture_keys={"sight.p2l.greet","sight.p2l.bow","sight.p2l.cheer","sight.p2l.dance"};
struct GestureRequest {std::string id;uint64_t generation;int64_t expires;};

struct Runtime {
    void* handle=nullptr;
#define API(f) decltype(&::f) f=nullptr
    API(p2l_abi_version); API(p2l_rig_load_ex); API(p2l_rig_free);
    API(p2l_rig_failure); API(p2l_canvas); API(p2l_parameter_count);
    API(p2l_parameter_id); API(p2l_parameter_range); API(p2l_set_parameter);
    API(p2l_evaluate); API(p2l_update); API(p2l_render);
    API(p2l_clear_parameter_overrides); API(p2l_set_parameter_override);
    API(p2l_mesh_count); API(p2l_texture_count); API(p2l_texture_png);
    API(p2l_mesh_blend); API(p2l_mesh_alpha_blend); API(p2l_mesh_texture);
    API(p2l_mesh_vertex_count); API(p2l_mesh_indices); API(p2l_mesh_uvs);
    API(p2l_mesh_masks); API(p2l_mesh_vertices); API(p2l_mesh_opacity);
    API(p2l_mesh_colors); API(p2l_render_commands);
    API(p2l_clip_count); API(p2l_clip_id); API(p2l_clip_name); API(p2l_play); API(p2l_clip_info);
    API(p2l_play_layer); API(p2l_layer_state); API(p2l_clip_finished);
    API(p2l_expression_count); API(p2l_expression_id); API(p2l_expression_name); API(p2l_expression);
    API(p2l_update_stages); API(p2l_role_parameters);
#undef API
    P2lRig* rig=nullptr;
    std::vector<sight::live2d::Parameter> parameters;
    std::vector<std::string> lips;
    sight::live2d::CompiledParameters compiled_parameters;
    sight::live2d::IndexedValues mapped;
    float cw=0,ch=0;
    Choices clips,expressions,gestures;
    std::string selected_clip,selected_expression;
    bool gesture_active=false;
    ~Runtime(){if(rig)p2l_rig_free(rig);if(handle)dlclose(handle);}
    bool load(const std::string& path,std::string& error){
        handle=dlopen(SIGHT_P2L_LIBRARY_PATH,RTLD_NOW|RTLD_LOCAL);
        if(!handle){error="Portable runtime unavailable";return false;}
#define LOAD(f) f=reinterpret_cast<decltype(f)>(dlsym(handle,#f));if(!f){error="Missing runtime symbol: " #f;return false;}
        LOAD(p2l_abi_version); LOAD(p2l_rig_load_ex); LOAD(p2l_rig_free);
        LOAD(p2l_rig_failure); LOAD(p2l_canvas); LOAD(p2l_parameter_count);
        LOAD(p2l_parameter_id); LOAD(p2l_parameter_range); LOAD(p2l_set_parameter);
        LOAD(p2l_evaluate); LOAD(p2l_update); LOAD(p2l_render);
        LOAD(p2l_clear_parameter_overrides); LOAD(p2l_set_parameter_override);
        LOAD(p2l_mesh_count); LOAD(p2l_texture_count); LOAD(p2l_texture_png);
        LOAD(p2l_mesh_blend); LOAD(p2l_mesh_alpha_blend); LOAD(p2l_mesh_texture);
        LOAD(p2l_mesh_vertex_count); LOAD(p2l_mesh_indices); LOAD(p2l_mesh_uvs);
        LOAD(p2l_mesh_masks); LOAD(p2l_mesh_vertices); LOAD(p2l_mesh_opacity);
        LOAD(p2l_mesh_colors); LOAD(p2l_render_commands);
        LOAD(p2l_clip_count); LOAD(p2l_clip_id); LOAD(p2l_clip_name); LOAD(p2l_play); LOAD(p2l_clip_info);
        LOAD(p2l_play_layer); LOAD(p2l_layer_state); LOAD(p2l_clip_finished);
        LOAD(p2l_expression_count); LOAD(p2l_expression_id); LOAD(p2l_expression_name); LOAD(p2l_expression);
        LOAD(p2l_update_stages); LOAD(p2l_role_parameters);
#undef LOAD
        if(!P2L_ABI_COMPATIBLE(p2l_abi_version())){error="Incompatible portable runtime ABI";return false;}
        std::error_code ec;
        if(!std::filesystem::is_regular_file(path,ec)){error="Missing or non-regular portable model";return false;}
        std::ifstream file(path,std::ios::binary|std::ios::ate);
        const auto n=file.tellg();
        if(n<=0||n>128*1024*1024){error="Missing or oversized portable model";return false;}
        std::vector<uint8_t> bytes(static_cast<size_t>(n));
        file.seekg(0);
        if(!file.read(reinterpret_cast<char*>(bytes.data()),n)){error="Cannot read portable model";return false;}
        char msg[512]{};
        rig=p2l_rig_load_ex(bytes.data(),bytes.size(),P2L_LOAD_VERIFY_CRC,msg,sizeof msg);
        if(!rig){error=std::string("Portable model rejected: ")+msg;return false;}
        p2l_canvas(rig,&cw,&ch);
        const auto count=p2l_parameter_count(rig);
        if(!std::isfinite(cw)||!std::isfinite(ch)||cw<=0||ch<=0||count>4096){error="Invalid canvas or parameter count";return false;}
        for(uint32_t i=0;i<count;++i){
            float lo=0,hi=0,def=0;
            const char* id=p2l_parameter_id(rig,i);
            if(!id||!p2l_parameter_range(rig,i,&lo,&hi,&def)){error="Invalid parameter";return false;}
            parameters.push_back({id,lo,def,hi});
        }
        const auto n_lips=p2l_role_parameters(rig,"LipSync",nullptr,0);
        if(n_lips>count){error="Invalid LipSync role";return false;}
        std::vector<uint32_t> role(n_lips);
        if(n_lips&&p2l_role_parameters(rig,"LipSync",role.data(),n_lips)!=n_lips){error="Invalid LipSync role";return false;}
        for(auto i:role){if(i>=count){error="Invalid LipSync parameter";return false;}lips.push_back(parameters[i].id);}
        compiled_parameters=sight::live2d::compile_parameters(parameters,lips);mapped.resize(parameters.size());
        auto choices=[&](Choices& out,auto count,auto id,auto name){
            const auto n=count(rig);
            if(n>4096)return false;
            for(uint32_t i=0;i<n;++i){
                const char* key=id(rig,i);const char* label=name(rig,i);
                if(!key||!*key)return false;
                out.emplace_back(key,label&&*label?label:key);
            }
            return true;
        };
        if(!choices(clips,p2l_clip_count,p2l_clip_id,p2l_clip_name)||
           !choices(expressions,p2l_expression_count,p2l_expression_id,p2l_expression_name)){
            error="Invalid authored animation inventory";return false;
        }
        for(uint32_t i=0;i<clips.size();++i){
            float duration=0;bool loop=true;
            if(p2l_clip_info(rig,i,&duration,nullptr,&loop,nullptr,nullptr)&&
                !loop&&std::isfinite(duration)&&duration>=.1f&&duration<=8.f)
                gestures.push_back(clips[i]);
        }
        return true;
    }
    static int32_t index(const Choices& options,const std::string& key){
        for(size_t i=0;i<options.size();++i)if(options[i].first==key)return int32_t(i);
        return -1;
    }
    bool select(const std::string& clip,const std::string& expression,bool repeat){
        const int32_t ci=index(clips,clip),ei=index(expressions,expression);
        if(clip!=selected_clip||(repeat&&ci>=0&&p2l_clip_finished(rig))){p2l_play(rig,ci);selected_clip=clip;}
        if(expression!=selected_expression){p2l_expression(rig,ei);selected_expression=expression;}
        return ci>=0||ei>=0;
    }
    void retire_gesture(){
        if(gesture_active){p2l_play_layer(rig,1,-1,0);gesture_active=false;}
    }
    bool perform(const std::optional<GestureRequest>& request){
        if(gesture_active){
            bool finished=false;
            if(!p2l_layer_state(rig,1,nullptr,nullptr,nullptr,&finished)||finished){
                retire_gesture();
            }
        }
        if(request){
            const auto ci=index(clips,request->id);
            if(ci>=0&&index(gestures,request->id)>=0)
                gesture_active=p2l_play_layer(rig,1,ci,1);
        }
        return gesture_active;
    }
};
// File identity is sampled only on load/capture, never on the tracking loop.
std::string rig_revision(const std::string& path){
    std::error_code error;
    if(!std::filesystem::is_regular_file(path,error))return {};
    const auto size=std::filesystem::file_size(path,error);
    if(error)return {};
    const auto time=std::filesystem::last_write_time(path,error);
    if(error)return {};
    return std::to_string(size)+":"+std::to_string(time.time_since_epoch().count());
}
constexpr char rest_key[]="head_rest_presets";
constexpr size_t rest_limit=16;
struct Config {
    std::string path,channel="face",body_channel,audio_uuid,motion_clip,expression;
    std::optional<sight::live2d::HeadPose> head_rest;
    std::string head_rest_revision;
    float lip_gain=4.f;
    uint32_t width=512,height=768;
    bool idle=true,gpu_meshes=false,articulation=false,repeat_motion=false;
};
struct Frame {
    uint64_t generation=0;
    uint32_t width=0,height=0;
    std::vector<uint8_t> rgba;
    std::shared_ptr<const sight::p2l_gpu::Pose> mesh_pose;
};
struct Source {
    obs_source_t* context=nullptr;
    std::mutex mutex;
    std::condition_variable cv;
    bool stop=false;
    uint64_t generation=0;
    Config config;
    std::shared_ptr<const Frame> latest,uploaded;
    std::string status="Choose a local .p2lrt";
    Choices clips,expressions,gestures;
    std::optional<GestureRequest> pending_gesture;
    std::array<obs_hotkey_id,4> hotkeys{OBS_INVALID_HOTKEY_ID,OBS_INVALID_HOTKEY_ID,OBS_INVALID_HOTKEY_ID,OBS_INVALID_HOTKEY_ID};
    std::atomic<uint32_t> width{512},height{768};
    std::atomic<uint64_t> current{0};
    std::atomic<int64_t> last_draw_ms{0};
    std::thread worker;
    gs_texture_t* texture=nullptr;
    std::unique_ptr<sight::p2l_gpu::Graphics> gpu;
    std::atomic<uint64_t> gpu_failed{~uint64_t{0}};
};
int64_t now_ms(){return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();}
bool requested(const Source* s){
    const auto last=s->last_draw_ms.load(std::memory_order_relaxed);
    return last!=0&&now_ms()-last<500;
}
// These helpers never access the rig, only the worker-published catalog.
// Callers holding mutex use exact, unique display names for named controls.
Choices::const_iterator named_gesture(const Choices& choices,std::string_view key){
    const auto found=std::find_if(choices.begin(),choices.end(),[&](const auto& x){return x.second==key;});
    if(found==choices.end()||std::count_if(choices.begin(),choices.end(),[&](const auto& x){return x.second==key;})!=1)
        return choices.end();
    return found;
}
bool trigger_gesture(Source* s,std::string_view key,bool named_only=false){
    if(key.empty()||key.size()>256||!requested(s)||obs_source_removed(s->context)||!obs_source_enabled(s->context))return false;
    std::lock_guard lock(s->mutex);
    if(s->stop)return false;
    auto found=named_only?s->gestures.cend():std::find_if(s->gestures.cbegin(),s->gestures.cend(),[&](const auto& x){return x.first==key;});
    if(found==s->gestures.cend())found=named_gesture(s->gestures,key);
    if(found==s->gestures.cend())return false;
    s->pending_gesture=GestureRequest{found->first,s->generation,now_ms()+500};
    s->cv.notify_one();
    return true;
}
std::string gesture_manifest(Source* s){
    std::lock_guard lock(s->mutex);
    std::string json="[";
    if(!s->stop)for(size_t i=0;i<gesture_names.size();++i){
        if(named_gesture(s->gestures,gesture_names[i])==s->gestures.cend())continue;
        if(json.size()>1)json+=",";
        json+="{\"id\":\"";json+=gesture_actions[i];json+="\",\"label\":\"";
        json+=gesture_names[i];json+="\"}";
    }
    return json+"]";
}
void worker(Source* s){
    uint64_t loaded=~uint64_t{0};
    std::unique_ptr<Runtime> runtime;
    std::shared_ptr<const sight::p2l_gpu::Model> mesh_model;
    sight::live2d::AudioTap audio;
    auto last=Clock::now();
    std::string active_revision;
    for(;;){
        Config c;uint64_t gen;std::optional<GestureRequest> gesture;
        {
            std::unique_lock lock(s->mutex);
            // No background rasterization for unrendered/hidden sources. The graphics
            // callback only publishes demand; it never waits on the worker.
            while(!s->stop&&!(requested(s)&&(runtime||loaded!=s->generation))){
                lock.unlock();audio.detach();if(runtime)runtime->retire_gesture();lock.lock();
                s->cv.wait_for(lock,std::chrono::milliseconds(100));
            }
            if(s->stop)return;
            c=s->config;gen=s->generation;
            if(s->pending_gesture&&s->pending_gesture->generation==gen&&s->pending_gesture->expires>=now_ms())
                gesture=std::move(s->pending_gesture);
            s->pending_gesture.reset();
        }
        const auto started=Clock::now();
        try{
        if(gen!=loaded){
            runtime.reset();mesh_model.reset();loaded=gen;last=started;active_revision.clear();
            std::string error;
            if(!c.path.empty()){
                const auto revision=rig_revision(c.path);
                auto candidate=std::make_unique<Runtime>();
                if(candidate->load(c.path,error)){
                    if(c.gpu_meshes)mesh_model=sight::p2l_gpu::load(*candidate);
                    runtime=std::move(candidate);
                    if(revision==rig_revision(c.path))active_revision=revision;
                }
            }
            std::lock_guard lock(s->mutex);
            if(gen==s->generation){
                s->status=c.path.empty()?"Choose a local .p2lrt":runtime?"Rendering portable model":error;
                s->clips=runtime?runtime->clips:Choices{};
                s->expressions=runtime?runtime->expressions:Choices{};
                s->gestures=runtime?runtime->gestures:Choices{};
                if(!error.empty())blog(LOG_WARNING,"[Sight/P2L] %s",error.c_str());
            }
        }
        if(!runtime)continue;
        audio.sync(c.audio_uuid,c.articulation);
        auto& r=*runtime;
        const float dt=std::clamp(std::chrono::duration<float>(started-last).count(),0.f,.1f);
        last=started;
        sight::TrackingSignal tracking;
        const bool fresh=sight::TrackingSignalBus::read(c.channel,std::chrono::milliseconds(750),tracking);
        sight::TrackingSignal body;
        const bool fresh_body=!c.body_channel.empty()&&sight::TrackingSignalBus::read(c.body_channel,std::chrono::milliseconds(500),body);
        sight::live2d::FrameInputs inputs{fresh?&tracking:nullptr,fresh_body?&body:nullptr};
        if(!active_revision.empty()&&active_revision==c.head_rest_revision)inputs.head_rest=c.head_rest;
        if(!c.audio_uuid.empty()){
            inputs.lip_sync=sight::live2d::LipSyncSource::AudioOnly;
            inputs.audio_opening=audio.level(c.lip_gain);
            if(c.articulation)inputs.articulation=audio.articulation();
        }
        sight::live2d::frame_parameters_into(inputs,r.parameters,r.lips,r.compiled_parameters,r.mapped);
        const bool base_motion=r.select(c.motion_clip,c.expression,c.repeat_motion);
        const bool authored=r.perform(gesture)||base_motion;
        const bool animate=c.idle||authored;
        r.p2l_clear_parameter_overrides(r.rig);
        for(uint32_t i=0;i<r.parameters.size();++i){
            const auto& p=r.parameters[i];
            const auto& value=r.mapped[i];
            r.p2l_set_parameter(r.rig,i,animate?p.neutral:value.value_or(p.neutral));
            if(animate&&value)r.p2l_set_parameter_override(r.rig,i,*value,1.f);
        }
        if(c.idle)r.p2l_update(r.rig,dt);
        else if(authored)r.p2l_update_stages(r.rig,dt,P2L_STAGE_CLIPS|P2L_STAGE_EXPRESSIONS);
        else r.p2l_evaluate(r.rig);
        auto frame=std::make_shared<Frame>();
        frame->generation=gen;frame->width=c.width;frame->height=c.height;
        if(mesh_model&&s->gpu_failed.load()!=gen){
            frame->mesh_pose=sight::p2l_gpu::snapshot(r,mesh_model,c.width,c.height);
            if(!frame->mesh_pose)mesh_model.reset();
        }
        bool ok=!r.p2l_rig_failure(r.rig);
        if(ok&&!frame->mesh_pose){
            frame->rgba.resize(size_t(c.width)*c.height*4);
            const float scale=std::min(c.width/r.cw,c.height/r.ch);
            const float transform[]={scale,0,0,scale,(c.width-r.cw*scale)*.5f,(c.height-r.ch*scale)*.5f};
            ok=r.p2l_render(r.rig,frame->rgba.data(),c.width,c.height,transform,0)&&!r.p2l_rig_failure(r.rig);
        }
        {
            std::unique_lock lock(s->mutex);
            if(s->stop)return;
            if(gen==s->generation){
                if(ok){
                    const bool direct=bool(frame->mesh_pose);
                    s->latest=std::move(frame);
                    s->status=std::string(direct?"Ready: GPU mesh frames, ":c.gpu_meshes?"Ready: software fallback, ":"Ready: software, ")+std::to_string(r.parameters.size())+" parameters";
                }
                else{s->latest.reset();s->status="Portable render failed";}
            }
            if(!ok){lock.unlock();runtime.reset();continue;}
            s->cv.wait_until(lock,started+std::chrono::milliseconds(33),[&]{return s->stop||gen!=s->generation;});
        }
        }catch(const std::exception& e){
            runtime.reset();loaded=gen;
            std::lock_guard lock(s->mutex);
            if(gen==s->generation){s->latest.reset();s->status="Portable worker failed";}
            blog(LOG_WARNING,"[Sight/P2L] Worker failed: %s",e.what());
        }
    }
}
void defaults(obs_data_t* d){
    obs_data_set_default_string(d,"model_path","");
    obs_data_set_default_string(d,"face_channel","face");
    obs_data_set_default_string(d,"body_channel","");
    obs_data_set_default_int(d,"width",512);obs_data_set_default_int(d,"height",768);
    obs_data_set_default_bool(d,"idle",true);
    obs_data_set_default_string(d,"motion_clip","");
    obs_data_set_default_bool(d,"repeat_motion",false);
    obs_data_set_default_string(d,"expression","");
    obs_data_set_default_bool(d,"gpu_meshes",false);
    obs_data_set_default_string(d,"audio_source_uuid","");
    obs_data_set_default_double(d,"lip_gain",4);
    obs_data_set_default_bool(d,"audio_articulation",false);
}
bool same_rest_slot(obs_data_t* p,const std::string& path,const std::string& channel){
    return path==obs_data_get_string(p,"path")&&channel==obs_data_get_string(p,"channel");
}
void update(void* data,obs_data_t* d){
    auto* s=static_cast<Source*>(data);
    Config c;
    c.path=obs_data_get_string(d,"model_path");c.channel=obs_data_get_string(d,"face_channel");c.body_channel=obs_data_get_string(d,"body_channel");
    if(auto* entries=obs_data_get_array(d,rest_key)){
        for(size_t i=0;i<std::min(rest_limit,obs_data_array_count(entries));++i){
            auto* entry=obs_data_array_item(entries,i);
            if(entry&&same_rest_slot(entry,c.path,c.channel)){
                const double yaw=obs_data_get_double(entry,"yaw"),pitch=obs_data_get_double(entry,"pitch"),
                    roll=obs_data_get_double(entry,"roll");
                const auto valid=[](double v){return std::isfinite(v)&&std::abs(v)<=180.;};
                if(valid(yaw)&&valid(pitch)&&valid(roll)&&
                   obs_data_has_user_value(entry,"yaw")&&obs_data_has_user_value(entry,"pitch")&&
                   obs_data_has_user_value(entry,"roll")){
                    c.head_rest_revision=obs_data_get_string(entry,"revision");
                    c.head_rest=sight::live2d::HeadPose{float(yaw),float(pitch),float(roll)};
                }
            }
            if(entry)obs_data_release(entry);
        }
        obs_data_array_release(entries);
    }
    c.width=std::clamp(obs_data_get_int(d,"width"),128LL,1024LL);
    c.height=std::clamp(obs_data_get_int(d,"height"),128LL,1024LL);
    c.idle=obs_data_get_bool(d,"idle");
    c.motion_clip=obs_data_get_string(d,"motion_clip");c.repeat_motion=obs_data_get_bool(d,"repeat_motion");
    c.expression=obs_data_get_string(d,"expression");
    c.gpu_meshes=obs_data_get_bool(d,"gpu_meshes");
    c.audio_uuid=obs_data_get_string(d,"audio_source_uuid");
    c.articulation=obs_data_get_bool(d,"audio_articulation");
    const double gain=obs_data_get_double(d,"lip_gain");
    c.lip_gain=std::isfinite(gain)?float(std::clamp(gain,.25,16.)):4.f;
    {
        std::lock_guard lock(s->mutex);
        if(c.path!=s->config.path||c.width!=s->config.width||c.height!=s->config.height||c.gpu_meshes!=s->config.gpu_meshes){
            ++s->generation;s->current=s->generation;s->latest.reset();s->status="Loading portable model";s->clips.clear();s->expressions.clear();s->gestures.clear();s->pending_gesture.reset();
        }
        s->width=c.width;s->height=c.height;s->config=std::move(c);
    }
    s->cv.notify_one();
}
void* create(obs_data_t* d,obs_source_t* context){
    auto s=std::make_unique<Source>();s->context=context;update(s.get(),d);
    try{s->worker=std::thread(worker,s.get());}catch(...){return nullptr;}
    for(size_t i=0;i<gesture_names.size();++i)
        s->hotkeys[i]=obs_hotkey_register_source(context,gesture_keys[i],gesture_names[i],
            [](void* data,obs_hotkey_id id,obs_hotkey_t*,bool pressed){
                if(!pressed)return;
                auto* source=static_cast<Source*>(data);
                for(size_t n=0;n<gesture_names.size();++n)if(source->hotkeys[n]==id){trigger_gesture(source,gesture_names[n],true);break;}
            },s.get());
    proc_handler_add(obs_source_get_proc_handler(context),
        "void sight_p2l_gesture_v1(in string clip, out bool accepted)",
        [](void* data,calldata_t* args){
            const char* clip=calldata_string(args,"clip");
            calldata_set_bool(args,"accepted",clip&&trigger_gesture(static_cast<Source*>(data),clip));
        },s.get());
    auto* proc=obs_source_get_proc_handler(context);
    proc_handler_add(proc,"void mqr_source_actions_v1(out string json)",[](void* data,calldata_t* args){
        try{
            const auto json=gesture_manifest(static_cast<Source*>(data));
            calldata_set_string(args,"json",json.c_str());
        }catch(...){calldata_set_string(args,"json","[]");}
    },s.get());
    proc_handler_add(proc,"void mqr_source_action_v1(string id, out bool accepted)",[](void* data,calldata_t* args){
        calldata_set_bool(args,"accepted",false);
        const char* id=calldata_string(args,"id");
        if(!id)return;
        try{
            for(size_t i=0;i<gesture_actions.size();++i)
                if(std::string_view(id)==gesture_actions[i]){
                    calldata_set_bool(args,"accepted",trigger_gesture(static_cast<Source*>(data),gesture_names[i],true));return;
                }
        }catch(...){}
    },s.get());
    blog(LOG_INFO,"[Sight/P2L] SIGHT_P2L_ACTIONS_20261206_R2");
    return s.release();
}
void destroy(void* data){
    auto* s=static_cast<Source*>(data);
    for(auto id:s->hotkeys)if(id!=OBS_INVALID_HOTKEY_ID)obs_hotkey_unregister(id);
    {std::lock_guard lock(s->mutex);s->stop=true;}
    s->cv.notify_one();if(s->worker.joinable())s->worker.join();
    obs_enter_graphics();s->gpu.reset();if(s->texture)gs_texture_destroy(s->texture);obs_leave_graphics();delete s;
}
const char* name(void*){return "lll.sight PSD2Live Avatar (Native)";}
uint32_t width(void* d){return static_cast<Source*>(d)->width;}
uint32_t height(void* d){return static_cast<Source*>(d)->height;}
template<bool Capture>
bool change_head_rest(obs_properties_t* props,obs_property_t*,void* data){
    auto* s=static_cast<Source*>(data);
    if(!s)return false;
    auto show=[&](const char* message){
        obs_property_set_description(obs_properties_get(props,"head_rest_status"),message);
        return true;
    };
    auto* settings=obs_source_get_settings(s->context);
    const std::string path=obs_data_get_string(settings,"model_path"),channel=obs_data_get_string(settings,"face_channel");
    if(path.empty()||channel.empty()){
        obs_data_release(settings);
        return show("Choose a portable rig and face channel first.");
    }
    std::optional<sight::live2d::HeadPose> pose;
    std::string revision;
    if constexpr(Capture){
        revision=rig_revision(path);
        if(revision.empty()){
            obs_data_release(settings);
            return show("Cannot read the selected portable rig.");
        }
        const auto face=sight::TrackingSignalBus::read_shared(channel,std::chrono::milliseconds(300));
        pose=sight::live2d::face_head_pose(face.get());
        if(!pose){
            obs_data_release(settings);
            return show("No fresh face pose. Look at the camera and try again.");
        }
    }
    auto* entries=obs_data_get_array(settings,rest_key);
    auto* revised=obs_data_array_create();
    if(pose){
        auto* entry=obs_data_create();
        obs_data_set_string(entry,"path",path.c_str());obs_data_set_string(entry,"channel",channel.c_str());
        obs_data_set_string(entry,"revision",revision.c_str());
        obs_data_set_double(entry,"yaw",pose->yaw);obs_data_set_double(entry,"pitch",pose->pitch);
        obs_data_set_double(entry,"roll",pose->roll);
        obs_data_array_push_back(revised,entry);obs_data_release(entry);
    }
    if(entries){
        for(size_t i=0;i<std::min(rest_limit,obs_data_array_count(entries))&&obs_data_array_count(revised)<rest_limit;++i){
            auto* entry=obs_data_array_item(entries,i);
            if(entry&&!same_rest_slot(entry,path,channel))obs_data_array_push_back(revised,entry);
            if(entry)obs_data_release(entry);
        }
        obs_data_array_release(entries);
    }
    // The Properties dialog may keep its own settings object. Persist through OBS and
    // mirror the change in the source settings handle that OBS returned.
    obs_data_set_array(settings,rest_key,revised);
    obs_source_update(s->context,settings);
    obs_data_array_release(revised);obs_data_release(settings);
    return show(Capture?"Rest head pose captured for this rig and face channel.":"Rest head pose reset for this rig and face channel.");
}
obs_properties_t* properties(void* data){
    auto* p=obs_properties_create();
    auto* s=static_cast<Source*>(data);
    obs_properties_add_path(p,"model_path","Local portable model",OBS_PATH_FILE,"PSD2Live (*.p2lrt)",sight_preferences::directory().c_str());
    sight::discovery::add_picker(p,s?s->context:nullptr,"face_channel","Sight Face Motion Channel","face",sight::TrackingKind::Face);
    sight::discovery::add_picker(p,s?s->context:nullptr,"body_channel","Optional Sight Body Motion Channel","",sight::TrackingKind::Body);
    obs_properties_add_text(p,"head_rest_status",
        "Look at the camera in your resting position, then capture to center head motion. This does not change facial expressions.",OBS_TEXT_INFO);
    obs_properties_add_button2(p,"capture_head_rest","Capture resting head pose",change_head_rest<true>,s);
    obs_properties_add_button2(p,"reset_head_rest","Reset resting head pose",change_head_rest<false>,s);
    obs_properties_add_int(p,"width","Output Width",128,1024,1);
    obs_properties_add_int(p,"height","Output Height",128,1024,1);
    obs_properties_add_bool(p,"idle","Procedural animation and physics");
    auto* motion=obs_properties_add_list(p,"motion_clip","Authored motion",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    auto* expression=obs_properties_add_list(p,"expression","Authored expression",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(motion,"None","");
    obs_property_list_add_string(expression,"None","");
    if(s){
        std::lock_guard lock(s->mutex);
        for(const auto& [id,label]:s->clips)obs_property_list_add_string(motion,label.c_str(),id.c_str());
        for(const auto& [id,label]:s->expressions)obs_property_list_add_string(expression,label.c_str(),id.c_str());
        sight::discovery::retain_missing(motion,s->config.motion_clip);
        sight::discovery::retain_missing(expression,s->config.expression);
    }
    obs_properties_add_bool(p,"repeat_motion","Repeat selected one-shot motion");
    obs_properties_add_text(p,"gesture_help","Trigger Greet / Bow / Cheer / Dance using OBS Hotkeys. Live tracking retains parameter priority.",OBS_TEXT_INFO);
    obs_properties_add_bool(p,"gpu_meshes","Experimental direct GPU mesh rendering");
    auto* audio=obs_properties_add_list(p,"audio_source_uuid","Lip sync audio source",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(audio,"None (face tracking only)","");
    obs_enum_sources([](void* param,obs_source_t* source){
        if(obs_source_get_output_flags(source)&OBS_SOURCE_AUDIO)
            obs_property_list_add_string(static_cast<obs_property_t*>(param),obs_source_get_name(source),obs_source_get_uuid(source));
        return true;
    },audio);
    if(s){
        std::lock_guard lock(s->mutex);
        sight::discovery::retain_missing(audio,s->config.audio_uuid);
    }
    obs_properties_add_float_slider(p,"lip_gain","Lip sync sensitivity",.25,16,.25);
    obs_properties_add_bool(p,"audio_articulation","Acoustic vowel shapes (authored A/I/U/E/O)");
    std::string status="Choose a local .p2lrt";
    if(s){std::lock_guard lock(s->mutex);status=s->status;}
    obs_properties_add_text(p,"status",status.c_str(),OBS_TEXT_INFO);
    return p;
}
void render(void* data,gs_effect_t*){
    auto* s=static_cast<Source*>(data);
    const bool was_requested=requested(s);
    s->last_draw_ms.store(now_ms(),std::memory_order_relaxed);
    if(!was_requested)s->cv.notify_one();
    std::shared_ptr<const Frame> next;
    {
        std::unique_lock lock(s->mutex,std::try_to_lock);
        if(lock)next=s->latest;
        else next=s->uploaded;
    }
    if(s->uploaded&&s->uploaded->generation!=s->current){
        s->uploaded.reset();s->gpu.reset();
        if(s->texture){gs_texture_destroy(s->texture);s->texture=nullptr;}
    }
    if(!next||next->generation!=s->current){
        if(!next){s->uploaded.reset();s->gpu.reset();if(s->texture){gs_texture_destroy(s->texture);s->texture=nullptr;}}
        return;
    }
    if(next->mesh_pose){
        if(s->gpu_failed.load()==next->generation)return;
        if(!s->gpu||s->gpu->model!=next->mesh_pose->model){
            s->gpu=std::make_unique<sight::p2l_gpu::Graphics>();
            if(!s->gpu->init(next->mesh_pose->model)){
                s->gpu.reset();s->gpu_failed=next->generation;return;
            }
        }
        if(s->texture){gs_texture_destroy(s->texture);s->texture=nullptr;}
        if(next!=s->uploaded&&!s->gpu->update(*next->mesh_pose,next->width,next->height)){
            s->gpu.reset();s->gpu_failed=next->generation;return;
        }
        s->gpu->present(next->width,next->height);
        s->uploaded=next;return;
    }
    s->gpu.reset();
    if(next!=s->uploaded){
        if(!s->texture||!s->uploaded||next->width!=s->uploaded->width||next->height!=s->uploaded->height){
            if(s->texture)gs_texture_destroy(s->texture);
            s->texture=gs_texture_create(next->width,next->height,GS_RGBA,1,nullptr,GS_DYNAMIC);
        }
        if(!s->texture)return;
        gs_texture_set_image(s->texture,next->rgba.data(),next->width*4,false);
        s->uploaded=next;
    }
    if(!s->texture)return;
    gs_blend_state_push();gs_enable_blending(true);gs_blend_function(GS_BLEND_ONE,GS_BLEND_INVSRCALPHA);
    auto* effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    gs_effect_set_texture(gs_effect_get_param_by_name(effect,"image"),s->texture);
    while(gs_effect_loop(effect,"Draw"))gs_draw_sprite(s->texture,0,next->width,next->height);
    gs_blend_state_pop();
}
}
struct obs_source_info sight_native_p2lrt_source_info={
    .id="lll.sight.native_p2lrt_source",.type=OBS_SOURCE_TYPE_INPUT,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=name,.create=create,.destroy=destroy,.get_width=width,.get_height=height,
    .get_defaults=defaults,.get_properties=properties,.update=update,.video_render=render,
};
