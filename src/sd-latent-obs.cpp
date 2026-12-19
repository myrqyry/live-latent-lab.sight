#include "common/stream-model-health.hpp"
#include <obs-module.h>
#include <callback/proc.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/bmem.h>
#include <openssl/evp.h>
#include "core/sd_latent_client.hpp"
#include "core/sd_managed_runtime.hpp"
#include "core/native_sd_schedule.hpp"
#include "core/sd_latent_stream.hpp"
#include "core/sight_sd_tensor_v1.h"
#include "core/analysis_capture.hpp"
#include "core/stage_ticket.hpp"
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <thread>
#ifdef SIGHT_HAVE_SD_CANDIDATE_RECOVERY_UI
#include "ui/sd-candidate-recovery-dialog.hpp"
#include <QApplication>
#include <QDialog>
#include <QThread>
#endif

namespace {
using namespace sight::sdlatent;
using sight::sdwire::Client;
using sight::sdwire::Role;
using Clock=std::chrono::steady_clock;
uint64_t now_ns(){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());}
Registry& registry(){static Registry instance;return instance;}
constexpr uint64_t fresh_ns=500000000,demand_ns=250000000;
constexpr uint64_t generated_origin_ns=10000000000ULL,generated_ready_ns=1000000000;
uint64_t expires(const Frame& f){
    return f.generated?std::min(f.capture_ns+generated_origin_ns,f.ready_ns+generated_ready_ns):f.capture_ns+fresh_ns;
}
bool fresh(const Frame&f,uint64_t now){return now>=f.ready_ns&&now<=expires(f);}

struct Runtime{
    std::string worker,model,tae,worker_runtime;
    Identity identity;
    int admission_wait_ms=0;
    bool valid=false;
};
bool hash_file(const std::string&path,std::array<uint8_t,32>&digest){
    if(!std::filesystem::path(path).is_absolute())return false;
    std::ifstream in(path,std::ios::binary);if(!in)return false;
    auto ctx=std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)>(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)return false;
    std::array<char,65536> buf;
    while(in){in.read(buf.data(),buf.size());if(in.gcount()&&EVP_DigestUpdate(ctx.get(),buf.data(),size_t(in.gcount()))!=1)return false;}
    unsigned n=0;return in.eof()&&!in.bad()&&EVP_DigestFinal_ex(ctx.get(),digest.data(),&n)==1&&n==32;
}
// Config is trusted local configuration, never source settings. Resolve
// and hash once on the worker thread; restart OBS to change model files.
const Runtime& runtime_selection(){
    static const Runtime r=[]{
        Runtime r;std::string path;
        if(auto* e=std::getenv("SIGHT_SD_LATENT_CONFIG"))path=e;
        else if(char*p=obs_module_config_path("sd-latent.json")){path=p;bfree(p);}
        auto*d=obs_data_create_from_json_file(path.c_str());if(!d)return r;
        r.worker=obs_data_get_string(d,"worker");r.model=obs_data_get_string(d,"model");r.tae=obs_data_get_string(d,"tae");
        r.worker_runtime=obs_data_get_string(d,"worker_runtime");
        if(r.worker.empty()){
            if(char* data=obs_module_file("")){
                std::error_code ec;
                auto root=std::filesystem::absolute(data,ec);
                bfree(data);
                if(!ec)r.worker=managed_worker(root,r.worker,r.worker_runtime).string();
            }
            blog(LOG_INFO,"SIGHT_SD_MANAGED_WORKER_20261210 runtime=%s",
                r.worker_runtime.empty()?"pinned-v1":r.worker_runtime.c_str());
        }
        r.admission_wait_ms=int(std::clamp<int64_t>(obs_data_get_int(d,"worker_admission_wait_ms"),0,5000));
        obs_data_release(d);return r;
    }();return r;
}
const Runtime& runtime(){
    static const Runtime r=[]{
        Runtime r=runtime_selection();
        std::error_code ec;
        r.valid=std::filesystem::path(r.worker).is_absolute()&&std::filesystem::is_regular_file(r.worker,ec)&&
            hash_file(r.model,r.identity.model)&&hash_file(r.tae,r.identity.vae)&&r.identity.valid();
        if(!r.valid)blog(LOG_WARNING,"[Sight/SD latent] Invalid trusted runtime configuration");
        return r;
    }();return r;
}
int bounded(obs_data_t*d,const char*key,int lo,int hi){return int(std::clamp<int64_t>(obs_data_get_int(d,key),lo,hi));}
struct Settings {
    std::string name="diffusion",mix_name,output,prompt,prompt_schedule,seed_schedule;
    uint32_t transition_frames=0;
    sight::sd::TransitionTiming transition_timing;
    int64_t seed=42;
    uint32_t steps=1;
    float strength=.35f;
    bool publish=false;
    uint32_t view=0;
    float range=4.f;
    uint32_t resolution=256,idle=30,mode=0,channels=15,amount=50;
    int dx=1,dy=0;
    float step=1;
    bool operator==(const Settings&)const=default;
};
struct Base {
    std::atomic<bool> stop{false},online{false},publish{false};
    std::atomic<uint64_t> external_demand{0},last_output_ns{0};
    std::atomic<uint64_t> generation{1},demand{0},presentation{1};
    std::atomic<int64_t> pid{0},frames{0},drawn{0},edited{0},failed{0},stale_dropped{0};
    std::atomic<uint32_t> width{256},height{192},resolution{256};
    std::mutex settings_mutex;
    Settings settings;
    std::thread thread;
    Settings read(){std::lock_guard l(settings_mutex);return settings;}
    void blank(){online=false;last_output_ns=0;++presentation;}
};
void defaults(obs_data_t*d){
    obs_data_set_default_string(d,"stream_name","diffusion");
    obs_data_set_default_int(d,"resolution",256);obs_data_set_default_int(d,"idle_seconds",30);
    obs_data_set_default_int(d,"latent_channels",15);obs_data_set_default_int(d,"latent_amount",50);
    obs_data_set_default_int(d,"latent_dx",1);obs_data_set_default_double(d,"latent_step",1);
    obs_data_set_default_double(d,"tensor_range",4);
}
void update_base(Base& b,obs_data_t*d,bool encoder,bool stage=false){
    Settings s;
    s.name=obs_data_get_string(d,"stream_name");
    s.idle=bounded(d,"idle_seconds",0,600);
    if(encoder){auto w=bounded(d,"resolution",128,512);s.resolution=w>=512?512:w>=384?384:w>=256?256:128;}
    else{
        s.mode=bounded(d,"latent_mode",0,5);s.channels=bounded(d,"latent_channels",0,15);
        s.amount=bounded(d,"latent_amount",0,100);s.dx=int(bounded(d,"latent_dx",-128,128));s.dy=int(bounded(d,"latent_dy",-128,128));
        auto step=obs_data_get_double(d,"latent_step");s.step=std::isfinite(step)?float(std::clamp(step,.001,64.)):1.f;
        s.mix_name=obs_data_get_string(d,"mix_stream");
    }
    if(stage){
        s.publish=obs_data_get_bool(d,"publish_tensor");
        s.output=obs_data_get_string(d,"output_stream");
        s.prompt=obs_data_get_string(d,"prompt");
        if(s.prompt.size()>4096)s.prompt.resize(4096);
        s.prompt_schedule=obs_data_get_string(d,"prompt_schedule");
        s.seed_schedule=obs_data_get_string(d,"seed_schedule");
        s.transition_frames=bounded(d,"transition_frames",0,1000);
        s.transition_timing.prompt_curve=static_cast<sight::sd::TransitionCurve>(bounded(d,"prompt_curve",0,3));
        s.transition_timing.seed_curve=static_cast<sight::sd::TransitionCurve>(bounded(d,"seed_curve",0,3));
        s.transition_timing.seed_frames=obs_data_has_user_value(d,"seed_blend_frames")?bounded(d,"seed_blend_frames",-1,1000):-1;
        s.seed=obs_data_get_int(d,"seed");s.steps=bounded(d,"steps",1,8);
        auto strength=obs_data_get_double(d,"strength");
        s.strength=std::isfinite(strength)?float(std::clamp(strength,.01,.93)):.35f;
    }
    if(!stage&&!encoder){
        s.view=bounded(d,"output_view",0,4);
        auto range=obs_data_get_double(d,"tensor_range");
        s.range=std::isfinite(range)?float(std::clamp(range,.01,64.)):4.f;
    }
    std::lock_guard lock(b.settings_mutex);
    if(s.publish!=b.settings.publish){b.external_demand=0;b.publish=s.publish;}
    if(!(s==b.settings)){b.settings=std::move(s);b.resolution=b.settings.resolution;++b.generation;b.blank();}
}
void stats(void*data,calldata_t*d){
    auto*b=static_cast<Base*>(data);
    calldata_set_int(d,"frames",b->frames);calldata_set_int(d,"drawn",b->drawn);
    calldata_set_int(d,"edited",b->edited);calldata_set_int(d,"pid",b->pid);
    calldata_set_int(d,"failed",b->failed);
    calldata_set_int(d,"stale_dropped",b->stale_dropped);
}
sight_stream_health::Snapshot latent_health(Base*b){
    const auto stamp=b->last_output_ns.load(),now=now_ns();
    return {b->online&&stamp!=0&&now>=stamp,b->pid>0,b->failed>0,
        now>=stamp?(now-stamp)/1000000:0,"Local diffusion worker",b->read().name};
}
void register_stats(Base*b,obs_source_t*s){
    auto*proc=obs_source_get_proc_handler(s);
    proc_handler_add(proc,"void sight_sd_latent_stats_v1(out int frames, out int drawn, out int edited, out int pid, out int failed, out int stale_dropped)",stats,b);
    proc_handler_add(proc,sight_stream_health::signature,[](void*p,calldata_t*d){
        sight_stream_health::write(latent_health(static_cast<Base*>(p)),d);
    },b);
}

void stream_picker(obs_properties_t*p,const char*key,const char*label){
    auto*list=obs_properties_add_list(p,key,label,OBS_COMBO_TYPE_EDITABLE,OBS_COMBO_FORMAT_STRING);
    for(const auto&name:registry().names())obs_property_list_add_string(list,name.c_str(),name.c_str());
}
bool latent_controls(obs_properties_t*p,obs_property_t*,obs_data_t*d){
    const auto mode=bounded(d,"latent_mode",0,5);
    for(const char*key:{"latent_channels","latent_amount"})
        obs_property_set_visible(obs_properties_get(p,key),mode!=0);
    for(const char*key:{"latent_dx","latent_dy"})
        obs_property_set_visible(obs_properties_get(p,key),mode==2);
    obs_property_set_visible(obs_properties_get(p,"latent_step"),mode==3);
    obs_property_set_visible(obs_properties_get(p,"mix_stream"),mode==4);
    return true;
}
obs_properties_t*props(bool encoder,bool stage=false,Base* state=nullptr){
    auto*p=obs_properties_create();
    sight_stream_health::add<Base,latent_health>(p,state);
    if(encoder)obs_properties_add_text(p,"stream_name","Latent stream name",OBS_TEXT_DEFAULT);
    else stream_picker(p,"stream_name","Input latent stream");
    if(encoder){
        auto*r=obs_properties_add_list(p,"resolution","Latent image width",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
        for(int w:{128,256,384,512}){auto label=std::to_string(w);obs_property_list_add_int(r,label.c_str(),w);}
        obs_properties_add_text(p,"info","Publishes SD1/TAESD latents from an SDR source. Original source passes through; height rounds to a multiple of 64.",OBS_TEXT_INFO);
    }else{
        auto*r=obs_properties_add_list(p,"latent_mode","Latent effect",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
        for(auto*label:{"Off","Channel suppression","Spatial displacement","Quantization","Cross-source mixing","Temporal feedback"})
            obs_property_list_add_int(r,label,obs_property_list_item_count(r));
        auto*channels=obs_properties_add_list(p,"latent_channels","Latent channels",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
        obs_property_list_add_int(channels,"None",0);
        obs_property_list_add_int(channels,"All four channels",15);
        for(int mask=1;mask<15;++mask){
            std::string label;
            for(int bit=0;bit<4;++bit)if(mask&(1<<bit)){
                if(!label.empty())label+=" + ";
                label+=std::to_string(bit+1);
            }
            obs_property_list_add_int(channels,label.c_str(),mask);
        }
        obs_properties_add_int_slider(p,"latent_amount","Amount (%)",0,100,1);
        obs_properties_add_int(p,"latent_dx","Horizontal latent displacement",-128,128,1);
        obs_properties_add_int(p,"latent_dy","Vertical latent displacement",-128,128,1);
        obs_properties_add_float_slider(p,"latent_step","Quantization step",.001,64,.001);
        stream_picker(p,"mix_stream","Second latent stream");
        obs_property_set_modified_callback(r,latent_controls);
        auto*d=obs_data_create();
        if(state)obs_data_set_int(d,"latent_mode",state->read().mode);
        latent_controls(p,r,d);obs_data_release(d);

        if(!stage){
            auto*view=obs_properties_add_list(p,"output_view","Output view",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
            obs_property_list_add_int(view,"Reconstructed video",0);
            for(int c=0;c<4;c++){auto label="Latent channel "+std::to_string(c);obs_property_list_add_int(view,label.c_str(),c+1);}
            obs_properties_add_float_slider(p,"tensor_range","Preview symmetric range",.01,64,.01);
        }
        obs_properties_add_text(p,"info","Decodes compatible named FP32 streams. Alpha is opaque; missing/stale streams draw nothing.",OBS_TEXT_INFO);
    }
    obs_properties_add_int_slider(p,"idle_seconds","Unload inactive model after (seconds, 0 = never)",0,600,1);
#ifdef SIGHT_HAVE_SD_CANDIDATE_RECOVERY_UI
    // Read only trusted installed-worker configuration. Never initialize a
    // model or clear a journal from the OBS properties thread.
    const auto& selected=runtime_selection();
    if(selected.worker_runtime=="dgl-v1"&&std::filesystem::path(selected.worker).is_absolute()){
        obs_properties_add_button2(p,"sd_recovery","Diffusion runtime recovery…",[](obs_properties_t*,obs_property_t*,void*){
            auto* app=qobject_cast<QApplication*>(QCoreApplication::instance());
            if(!app||QThread::currentThread()!=app->thread())return false;
            std::unique_ptr<QDialog> dialog(sight_create_sd_candidate_recovery_dialog(
                QString::fromStdString(runtime_selection().worker),QApplication::activeWindow()));
            dialog->exec();
            return false;
        },nullptr);
    }
#endif
    return p;
}
struct Capture{
    uint64_t generation=0,time=0;
    uint32_t w=0,h=0;
    std::vector<uint8_t> rgba;
};
struct Encoder:Base{
    obs_source_t*source=nullptr;
    std::mutex input_mutex;
    Capture input;
    std::atomic<bool> busy{false};
    gs_texrender_t *full=nullptr,*scaled=nullptr;
    gs_stagesurf_t*stage=nullptr;
    sight::StageTicket ticket;
    uint32_t sw=0,sh=0,w=0,h=0;
    uint64_t graphics_generation=0,last_stage=0;
};
void encoder_run(Encoder*f){
    Client client;
    std::unique_ptr<Publisher> pub;
    uint64_t generation=0,seq=0,epoch=1;
    Settings s;
    auto close=[&]{pub.reset();client.close();f->pid=0;f->blank();seq=0;};
    while(!f->stop){
        auto g=f->generation.load();
        if(g!=generation){close();generation=g;s=f->read();f->failed=0;}
        auto last=f->demand.load(),now=now_ns();
        auto elapsed=last&&now>=last?now-last:UINT64_MAX;
        if(elapsed>demand_ns){
            if(pub){pub.reset();seq=0;f->blank();}
            if(s.idle&&elapsed>=uint64_t(s.idle)*1000000000&&client.active()){client.close();f->pid=0;}
            {std::lock_guard lock(f->input_mutex);f->input={};f->busy=false;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));continue;
        }
        Capture frame;
        {std::lock_guard lock(f->input_mutex);frame=std::move(f->input);f->input={};}
        if(frame.rgba.empty()){std::this_thread::sleep_for(std::chrono::milliseconds(5));continue;}
        auto cancel=[&]{return f->stop||f->generation!=g;};
        try{
            if(frame.generation==g&&now>=frame.time&&now-frame.time<fresh_ns&&!cancel()){
                const auto&r=runtime();
                if(!r.valid||cancel())throw std::runtime_error("runtime unavailable");
                if(!pub){pub=registry().publish(s.name,r.identity);seq=0;epoch=1;}
                if(!pub)throw std::runtime_error("stream name unavailable");
                if(!client.active()&&!client.start(r.worker,r.tae,Role::encode))throw std::runtime_error("encoder launch");
                f->pid=client.pid();
                std::vector<uint8_t> rgb(size_t(frame.w)*frame.h*3);
                for(size_t i=0,j=0;i<frame.rgba.size();i+=4,j+=3)
                    std::memcpy(rgb.data()+j,frame.rgba.data()+i,3);
                std::vector<float> z;
                const int timeout=seq?1500+r.admission_wait_ms:15000;
                if(!client.encode(frame.w,frame.h,rgb,z,timeout,cancel))throw std::runtime_error("encode failed");
                if(!cancel()){
                    const auto done=now_ns();
                    // The worker can remain warm even when its result is too old.
                    // Never publish expired captures or advance stream sequence
                    // for discarded work. Graphics keeps only one pending input.
                    if(done<frame.time||done-frame.time>=fresh_ns){
                        ++f->stale_dropped;
                    }else{
                        if(!pub->push(epoch,++seq,frame.w/8,frame.h/8,frame.time,std::move(z)))throw std::runtime_error("publish failed");
                        f->last_output_ns=now_ns();f->online=true;++f->frames;
                    }
                }
            }
        }catch(...){close();++f->failed;std::this_thread::sleep_for(std::chrono::milliseconds(100));}
        f->busy=false;
    }
    close();
}
bool capture(Encoder*f,obs_source_t*target,uint32_t sw,uint32_t sh,uint32_t w,uint32_t h){
    if(!f->full)f->full=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->scaled)f->scaled=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->full||!f->scaled)return false;
    gs_texrender_reset(f->full);if(!gs_texrender_begin(f->full,sw,sh))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();gs_ortho(0,float(sw),0,float(sh),-100,100);
    vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
    gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
    sight_draw_analysis_source(target);
    gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->full);
    auto*tex=gs_texrender_get_texture(f->full);if(!tex)return false;
    gs_texrender_reset(f->scaled);if(!gs_texrender_begin(f->scaled,w,h))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();gs_ortho(0,float(w),0,float(h),-100,100);
    gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
    auto*effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if(effect){gs_effect_set_texture(gs_effect_get_param_by_name(effect,"image"),tex);while(gs_effect_loop(effect,"Draw"))gs_draw_sprite(tex,0,w,h);}
    gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->scaled);
    return effect&&gs_texrender_get_texture(f->scaled);
}
void encoder_render(void*data,gs_effect_t*){
    auto*f=static_cast<Encoder*>(data);
    auto dry=[&]{obs_source_skip_video_filter(f->source);};
    auto*target=obs_filter_get_target(f->source);
    auto sw=target?obs_source_get_base_width(target):0,sh=target?obs_source_get_base_height(target):0;
    const enum gs_color_space preferred=GS_CS_SRGB;
    if(!target||!obs_filter_get_parent(f->source)||!sw||!sh||sw>4096||sh>2160||
       gs_get_color_space()!=GS_CS_SRGB||obs_source_get_color_space(target,1,&preferred)!=GS_CS_SRGB){
        if(f->sw){++f->generation;f->sw=0;f->ticket.clear();}dry();return;
    }
    f->demand=now_ns();
    const auto w=f->resolution.load(),h=uint32_t(std::clamp<long>(std::lround(double(sh)*w/sw/64),1,16)*64);
    auto g=f->generation.load();
    if(f->graphics_generation!=g||sw!=f->sw||sh!=f->sh||w!=f->w||h!=f->h){
        if(f->graphics_generation==g&&f->sw)g=++f->generation;
        f->graphics_generation=g;f->sw=sw;f->sh=sh;f->w=w;f->h=h;f->ticket.clear();
        if(f->stage){gs_stagesurface_destroy(f->stage);f->stage=nullptr;}
    }
    auto now=Clock::now();auto video=obs_get_video_frame_time();
    const auto action=f->ticket.action(video,g,sw,sh,now);
    if(action==sight::StageAction::Discard)f->ticket.clear();
    else if(action==sight::StageAction::Read&&!f->busy){
        if(!f->busy&&f->generation==g){
            Capture frame;
            uint8_t*p=nullptr;uint32_t pitch=0;
            if(f->stage&&gs_stagesurface_map(f->stage,&p,&pitch)){
                if(p&&pitch>=w*4){
                    frame.generation=g;frame.w=w;frame.h=h;
                    frame.time=uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(f->ticket.captured.time_since_epoch()).count());
                    frame.rgba.resize(size_t(w)*h*4);
                    for(uint32_t y=0;y<h;y++)memcpy(frame.rgba.data()+size_t(y)*w*4,p+size_t(y)*pitch,w*4);

                }
                gs_stagesurface_unmap(f->stage);
            }
            f->ticket.clear();
            std::unique_lock lock(f->input_mutex,std::try_to_lock);
            if(lock&&!frame.rgba.empty()&&!f->busy&&f->generation==g){f->input=std::move(frame);f->busy=true;}
        }
    }
    if(!f->ticket.pending&&!f->busy&&video!=f->last_stage&&f->generation==g){
        if(!f->stage)f->stage=gs_stagesurface_create(w,h,GS_RGBA);
        if(f->stage&&capture(f,target,sw,sh,w,h)){
            gs_stage_texture(f->stage,gs_texrender_get_texture(f->scaled));
            f->ticket.begin(video,g,sw,sh,w,h,now);f->last_stage=video;
        }
    }
    dry();
}
void*encoder_create(obs_data_t*d,obs_source_t*s){auto*f=new Encoder;f->source=s;update_base(*f,d,true);register_stats(f,s);f->thread=std::thread(encoder_run,f);return f;}
void encoder_destroy(void*data){
    auto*f=static_cast<Encoder*>(data);f->stop=true;if(f->thread.joinable())f->thread.join();
    obs_enter_graphics();if(f->full)gs_texrender_destroy(f->full);if(f->scaled)gs_texrender_destroy(f->scaled);if(f->stage)gs_stagesurface_destroy(f->stage);obs_leave_graphics();delete f;
}
struct Image{
    std::vector<uint8_t> rgba;
    uint32_t w=0,h=0;
    uint64_t generation=0,presentation=0,sequence=0,expiry=0;
};
struct Decoder:Base{
    std::mutex image_mutex;
    Image image;
    gs_texture_t*texture=nullptr;
    uint64_t shown_gen=0,shown_presentation=0,shown_seq=0,shown_expiry=0;
};
void decoder_run(Decoder*f){
    Client client;
    std::unique_ptr<Subscriber> sub,mix;
    std::shared_ptr<const Frame> reference,previous;
    uint64_t generation=0,last_work=0;
    Settings s;
    auto reset=[&]{f->blank();sub.reset();mix.reset();reference.reset();previous.reset();};
    auto close=[&]{reset();client.close();f->pid=0;};
    bool paused=false;
    auto retire=[&](uint64_t now){if(s.idle&&client.active()&&now-last_work>=uint64_t(s.idle)*1000000000){client.close();f->pid=0;}};
    while(!f->stop){
        auto g=f->generation.load();
        if(g!=generation){reset();generation=g;s=f->read();f->failed=0;}
        auto last=f->demand.load(),now=now_ns();
        auto elapsed=last&&now>=last?now-last:UINT64_MAX;
        if(elapsed>demand_ns){
            if(!paused){f->blank();sub.reset();mix.reset();reference.reset();previous.reset();paused=true;}
            if(s.idle&&elapsed>=uint64_t(s.idle)*1000000000&&client.active()){client.close();f->pid=0;}
            std::this_thread::sleep_for(std::chrono::milliseconds(15));continue;
        }
        paused=false;
        auto cancel=[&]{return f->stop||f->generation!=g;};
        try{
            const auto&r=runtime();
            if(!r.valid||cancel())throw std::runtime_error("runtime unavailable");
            registry().request(s.name,r.identity,now_ns());
            if(s.mode==4&&s.amount&&s.channels)registry().request(s.mix_name,r.identity,now_ns());
            if(!sub)sub=registry().subscribe(s.name,r.identity);
            if(!sub){f->online=false;retire(now);std::this_thread::sleep_for(std::chrono::milliseconds(10));continue;}
            auto read=sub->poll();
            if(read.closed){close();continue;}
            if(read.reset){f->blank();previous.reset();}
            if(!read.frame){retire(now);std::this_thread::sleep_for(std::chrono::milliseconds(5));continue;}
            auto& frame=*read.frame;
            now=now_ns();
            if(!fresh(frame,now)){f->online=false;retire(now);continue;}
            if(s.mode==4){
                if(!mix)mix=registry().subscribe(s.mix_name,r.identity);
                if(mix){auto other=mix->poll();if(other.closed){mix.reset();reference.reset();}else if(other.reset||other.frame)reference=other.frame;}
            }
            auto ref=s.mode==4?reference:s.mode==5?previous:nullptr;
            const bool usable=ref&&fresh(*ref,now)&&
                (s.mode!=4||(mix&&mix->current(*ref)&&
                 std::max(ref->capture_ns,frame.capture_ns)-std::min(ref->capture_ns,frame.capture_ns)<=250000000));
            std::vector<float> transformed;
            const std::vector<float>* values=&frame.values;
            if(s.mode&&s.amount&&s.channels&&(s.mode<4||usable)){
                transformed.resize(values->size());
                if(sight_sd_latent_process_v1(frame.meta,values->data(),values->size(),ref?ref->meta:sight_sd_latent_meta_v1{},
                   ref?ref->values.data():nullptr,ref?ref->values.size():0,
                   {s.mode,s.channels,s.amount/100.f,s.dx,s.dy,s.step},transformed.data(),transformed.size())){
                    values=&transformed;++f->edited;
                }
            }
            if(!s.view){
                if(!client.active()&&!client.start(r.worker,r.tae,Role::decode))throw std::runtime_error("decoder launch");
                f->pid=client.pid();last_work=now_ns();
            }else retire(now_ns());
            Image image;image.w=frame.meta.width*8;image.h=frame.meta.height*8;
            image.generation=g;image.presentation=f->presentation;image.sequence=frame.meta.sequence;image.expiry=expires(frame);
            std::vector<uint8_t> rgb;
            uint64_t last_refresh=0;
            auto during_decode=[&]{
                if(f->stop)return true;
                const auto last_render=f->demand.load(),t=now_ns();
                if(f->generation==g&&last_render&&t>=last_render&&t-last_render<=demand_ns&&t-last_refresh>=50000000){
                    registry().request(s.name,r.identity,t);
                    if(s.mode==4&&s.amount&&s.channels)registry().request(s.mix_name,r.identity,t);
                    last_refresh=t;
                }
                return false;
            };
            if(!s.view){
                if(!client.decode(image.w,image.h,*values,rgb,15000,during_decode))throw std::runtime_error("decode failed");
                last_work=now_ns();
            }
            if(s.mode==5){
                // Retain previous processed tensor, not decoded pixels.
                auto held=std::make_shared<Frame>(frame);held->values=*values;previous=std::move(held);
            }else previous.reset();
            if(!cancel()&&fresh(frame,now_ns())&&sub->current(frame)){
                image.rgba.resize(size_t(image.w)*image.h*4);
                if(s.view){
                    const auto lw=frame.meta.width,lh=frame.meta.height;
                    const auto* channel=values->data()+size_t(s.view-1)*lw*lh;
                    for(uint32_t y=0;y<image.h;y++)for(uint32_t x=0;x<image.w;x++){
                        auto i=(size_t(y)*image.w+x)*4;
                        auto v=uint8_t(std::lround(255.f*std::clamp(.5f+channel[size_t(y/8)*lw+x/8]/(2*s.range),0.f,1.f)));
                        image.rgba[i]=image.rgba[i+1]=image.rgba[i+2]=v;image.rgba[i+3]=255;
                    }
                }else for(size_t i=0,j=0;i<rgb.size();i+=3,j+=4){memcpy(image.rgba.data()+j,rgb.data()+i,3);image.rgba[j+3]=255;}
                f->width=image.w;f->height=image.h;
                {std::lock_guard lock(f->image_mutex);f->image=std::move(image);}
                f->last_output_ns=now_ns();f->online=true;++f->frames;
            }
        }catch(...){close();++f->failed;std::this_thread::sleep_for(std::chrono::milliseconds(100));}
    }
    close();
}
void decoder_render(void*data,gs_effect_t*){
    auto*f=static_cast<Decoder*>(data);f->demand=now_ns();f->drawn=0;
    if(!f->online||gs_get_color_space()!=GS_CS_SRGB)return;
    Image image;
    {std::unique_lock lock(f->image_mutex,std::try_to_lock);if(lock&&!f->image.rgba.empty())image=std::move(f->image);}
    if(!image.rgba.empty()&&image.generation==f->generation&&image.presentation==f->presentation){
        if(!f->texture||gs_texture_get_width(f->texture)!=image.w||gs_texture_get_height(f->texture)!=image.h){
            if(f->texture)gs_texture_destroy(f->texture);f->texture=gs_texture_create(image.w,image.h,GS_RGBA,1,nullptr,GS_DYNAMIC);
        }
        if(f->texture){gs_texture_set_image(f->texture,image.rgba.data(),image.w*4,false);f->shown_gen=image.generation;f->shown_presentation=image.presentation;f->shown_seq=image.sequence;f->shown_expiry=image.expiry;}
    }
    const auto now=now_ns();
    if(!f->texture||!f->online||f->shown_gen!=f->generation||f->shown_presentation!=f->presentation||now>f->shown_expiry)return;
    auto*effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if(effect){gs_effect_set_texture(gs_effect_get_param_by_name(effect,"image"),f->texture);while(gs_effect_loop(effect,"Draw"))gs_draw_sprite(f->texture,0,0,0);f->drawn=f->shown_seq;}
}
void*decoder_create(obs_data_t*d,obs_source_t*s){auto*f=new Decoder;update_base(*f,d,false);register_stats(f,s);f->thread=std::thread(decoder_run,f);return f;}
void decoder_destroy(void*data){auto*f=static_cast<Decoder*>(data);f->stop=true;if(f->thread.joinable())f->thread.join();obs_enter_graphics();if(f->texture)gs_texture_destroy(f->texture);obs_leave_graphics();delete f;}
// Headless named transformation stages. They are only evaluated when
// an actual terminal decoder refreshes the graph's downstream demand.
struct Stage:Base {
    obs_source_t* source=nullptr;
    bool denoise=false;
    struct Snapshot{
        std::shared_ptr<const Frame> frame;
        sight_sd_tensor_v1 header{};
        uint64_t generation=0,presentation=0;
    };
    std::mutex snapshot_mutex;
    Snapshot snapshot;
    uint64_t publication_sequence=0; // stage worker only
};
void stage_read(void*data,calldata_t*args){
    auto*f=static_cast<Stage*>(data);
    calldata_set_bool(args,"available",false);
    auto*out=static_cast<sight_sd_tensor_v1*>(calldata_ptr(args,"snapshot"));
    auto*bytes=calldata_ptr(args,"data");
    if(!out||out->abi_version!=SIGHT_SD_TENSOR_ABI_V1||out->struct_size!=sizeof(*out))return;
    out->sequence=0;
    const auto capacity=calldata_int(args,"capacity"),age=calldata_int(args,"max_age_ms");
    if(!bytes||capacity<1||capacity>SIGHT_SD_TENSOR_MAX_BYTES||age<1||age>1000||!f->publish||!obs_source_enabled(f->source))return;
    const auto generation=f->generation.load(),presentation=f->presentation.load(),now=now_ns();
    f->external_demand=now;
    if(!f->online)return;
    Stage::Snapshot snap;
    {std::unique_lock l(f->snapshot_mutex,std::try_to_lock);if(!l)return;snap=f->snapshot;}
    const auto valid=[&]{
        const auto t=now_ns();
        return snap.frame&&snap.generation==generation&&snap.presentation==presentation&&
            f->generation==generation&&f->presentation==presentation&&f->publish&&f->online&&obs_source_enabled(f->source)&&
            t>=snap.header.published_ns&&t-snap.header.published_ns<=uint64_t(age)*1000000&&fresh(*snap.frame,t);
    };
    if(!valid()||snap.header.bytes>uint64_t(capacity))return;
    memcpy(bytes,snap.frame->values.data(),snap.header.bytes);
    if(!valid())return;
    *out=snap.header;calldata_set_bool(args,"available",true);
}
void stage_run(Stage*f){
    Client client;
    std::unique_ptr<Publisher> pub;
    std::unique_ptr<Subscriber> sub,mix;
    std::shared_ptr<const Frame> previous,reference,last_input;
    uint64_t generation=0,epoch=1,seq=0,last_work=0;
    Settings s;
    sight::sd::AnimationSchedule schedule;
    bool schedule_valid=true;
    auto invalidate=[&]{
        if(pub)pub->invalidate();
        if(seq){++epoch;seq=0;}
        f->blank();{std::lock_guard l(f->snapshot_mutex);f->snapshot={};}
        previous.reset();reference.reset();last_input.reset();
    };
    auto reset=[&]{invalidate();sub.reset();mix.reset();};
    auto close_worker=[&]{client.close();f->pid=0;};
    auto sleep=[](int ms){std::this_thread::sleep_for(std::chrono::milliseconds(ms));};
    while(!f->stop){
        const auto g=f->generation.load();
        if(g!=generation){
            reset();pub.reset();epoch=1;seq=0;generation=g;s=f->read();f->failed=0;
            std::string error;
            schedule_valid=schedule.parse("",s.prompt_schedule,error,s.seed_schedule)&&
                (!s.transition_frames||schedule.can_blend(s.prompt));
            if(!schedule_valid)blog(LOG_WARNING,"[Sight latent] Invalid denoiser keyframes: %s",error.c_str());
        }
        try{
            const auto&r=runtime();
            if(!r.valid)throw std::runtime_error("runtime unavailable");
            if(!obs_source_enabled(f->source)){
                if(pub){reset();pub.reset();epoch=1;seq=0;}
                if(s.idle&&client.active()&&now_ns()-last_work>=uint64_t(s.idle)*1000000000)close_worker();
                sleep(15);continue;
            }
            if(!pub){
                std::vector<std::string> deps{s.name};
                if(s.mode==4&&s.amount&&s.channels)deps.push_back(s.mix_name);
                pub=registry().publish(s.output,r.identity,std::move(deps));
                if(!pub)throw std::runtime_error("invalid output name, duplicate or cyclic dependency");
            }
            auto refresh_external=[&]{
                const auto ext=f->external_demand.load(),t=now_ns();
                if(s.publish&&f->publish&&f->generation==g&&ext&&t>=ext&&t-ext<=demand_ns)
                    registry().request(s.output,r.identity,t);
            };
            refresh_external();
            const auto demand=pub->last_demand();
            auto now=now_ns();
            const bool active=obs_source_enabled(f->source)&&demand&&now>=demand&&now-demand<=demand_ns;
            if(!active){
                if(sub||last_input)reset();
                if(s.idle&&client.active()&&now-last_work>=uint64_t(s.idle)*1000000000)close_worker();
                sleep(15);continue;
            }
            if(!sub)sub=registry().subscribe(s.name,r.identity);
            if(!sub){if(last_input)invalidate();if(s.idle&&client.active()&&now-last_work>=uint64_t(s.idle)*1000000000)close_worker();sleep(10);continue;}
            auto read=sub->poll();
            if(read.closed){reset();sleep(5);continue;}
            if(read.reset)invalidate();
            if(!read.frame){
                if(last_input&&!fresh(*last_input,now))invalidate();
                if(s.idle&&client.active()&&now-last_work>=uint64_t(s.idle)*1000000000)close_worker();
                sleep(5);continue;
            }
            auto& frame=*read.frame;
            now=now_ns();
            if(!fresh(frame,now)){invalidate();continue;}
            last_input=read.frame;
            if(s.mode==4){
                if(!mix)mix=registry().subscribe(s.mix_name,r.identity);
                if(mix){auto other=mix->poll();if(other.closed){mix.reset();reference.reset();}
                    else if(other.reset)reference=other.frame;else if(other.frame)reference=other.frame;}
            }
            const auto ref=s.mode==4?reference:s.mode==5?previous:nullptr;
            std::vector<float> values=frame.values;
            const bool usable=ref&&fresh(*ref,now)&&
                (s.mode!=4||(mix&&mix->current(*ref)&&
                 std::max(ref->capture_ns,frame.capture_ns)-std::min(ref->capture_ns,frame.capture_ns)<=250000000));
            if(s.mode&&s.amount&&s.channels&&(s.mode<4||usable)){
                if(sight_sd_latent_process_v1(frame.meta,frame.values.data(),frame.values.size(),
                    ref?ref->meta:sight_sd_latent_meta_v1{},ref?ref->values.data():nullptr,ref?ref->values.size():0,
                    {s.mode,s.channels,s.amount/100.f,s.dx,s.dy,s.step},values.data(),values.size()))++f->edited;
            }
            if(s.mode==5){auto held=std::make_shared<Frame>(frame);held->values=values;previous=std::move(held);}
            uint64_t ready=frame.ready_ns;
            bool generated=frame.generated;
            uint64_t last_refresh=0;
            auto cancel=[&]{
                if(f->stop||f->generation!=g||!obs_source_enabled(f->source))return true;
                if(now_ns()-last_refresh>=50000000){refresh_external();last_refresh=now_ns();}
                auto d=pub->last_demand(),t=now_ns();
                return !d||t<d||t-d>500000000;
            };
            if(f->denoise){
                if(!schedule_valid)throw std::runtime_error("invalid denoiser keyframes");
#ifndef SIGHT_HAVE_SD_LATENT_TRANSITIONS
                if(schedule.has_prompts()||schedule.has_seeds())throw std::runtime_error("denoiser transitions unavailable");
#endif
                if(!client.active()&&!client.start(r.worker,r.tae,Role::denoise,r.model))throw std::runtime_error("denoiser launch");
                f->pid=client.pid();
                std::vector<float> denoised;
                last_work=now_ns();
                bool success=false;
#ifdef SIGHT_HAVE_SD_LATENT_TRANSITIONS
                auto transition=schedule.evaluate(seq,{},s.prompt,s.transition_frames,true,s.seed,s.transition_timing);
                if(transition.prompt.size()>sight::sdwire::max_prompt||transition.prompt_target.size()>sight::sdwire::max_prompt)
                    throw std::runtime_error("denoiser keyframe prompt too long");
                if(transition.prompt_blend>0||transition.seed_blend>0){
                    success=client.denoise_transition(frame.meta.width*8,frame.meta.height*8,values,
                        transition.prompt,transition.seed,s.strength,s.steps,transition.prompt_target,
                        transition.prompt_blend,transition.seed_target,transition.seed_blend,denoised,30000,cancel);
                }else
                    success=client.denoise(frame.meta.width*8,frame.meta.height*8,values,transition.prompt,
                        transition.seed,s.strength,s.steps,denoised,30000,cancel);
                if(success&&(schedule.has_prompts()||schedule.has_seeds())&&(seq<3||seq%60==0))
                    blog(LOG_INFO,"SIGHT_LATENT_TRANSITION frame=%llu prompt=%.3f noise=%.3f seed=%lld",
                        (unsigned long long)seq,transition.prompt_blend,transition.seed_blend,(long long)transition.seed);
#else
                success=client.denoise(frame.meta.width*8,frame.meta.height*8,values,s.prompt,s.seed,s.strength,s.steps,denoised,30000,cancel);
#endif
                if(!success){
                    if(cancel()){reset();close_worker();continue;}
                    throw std::runtime_error("denoise failed");
                }
                values=std::move(denoised);generated=true;ready=now_ns();last_work=ready;
            }
            const auto done=now_ns();
            if(cancel()||!sub->current(frame)||done<frame.capture_ns||
               (generated?done>std::min(frame.capture_ns+generated_origin_ns,ready+generated_ready_ns):!fresh(frame,done))){invalidate();continue;}
            if(!pub->push(epoch,seq+1,frame.meta.width,frame.meta.height,frame.capture_ns,std::move(values),ready,generated))
                throw std::runtime_error("stage publish failed");
            ++seq;
            if(s.publish&&f->publish){
                auto frame=pub->snapshot();
                if(frame){
                    Stage::Snapshot snap;snap.frame=frame;snap.generation=g;snap.presentation=f->presentation;
                    auto& h=snap.header;h.abi_version=SIGHT_SD_TENSOR_ABI_V1;h.struct_size=sizeof(h);
                    h.bytes=uint32_t(frame->values.size()*sizeof(float));h.generated=frame->generated;h.meta=frame->meta;
                    h.sequence=++f->publication_sequence;h.capture_ns=frame->capture_ns;h.ready_ns=frame->ready_ns;
                    h.published_ns=now_ns();h.expires_ns=expires(*frame);
                    memcpy(h.stream_name,s.output.c_str(),s.output.size()+1);
                    std::lock_guard l(f->snapshot_mutex);f->snapshot=std::move(snap);
                }
            }
            f->last_output_ns=now_ns();f->online=true;++f->frames;
        }catch(...){
            reset();close_worker();++f->failed;sleep(100);
        }
    }
    pub.reset();close_worker();
}
void stage_defaults(obs_data_t*d,bool denoise){
    obs_data_set_default_int(d,"seed_blend_frames",-1);
    defaults(d);obs_data_set_default_string(d,"output_stream",denoise?"diffusion-generated":"diffusion-processed");
    obs_data_set_default_string(d,"prompt","");obs_data_set_default_int(d,"seed",42);
    obs_data_set_default_int(d,"steps",1);obs_data_set_default_double(d,"strength",.35);
}
obs_properties_t*stage_props(bool denoise,Base*state){
    auto*p=props(false,true,state);
    obs_properties_remove_by_name(p,"info");
    obs_properties_add_text(p,"output_stream","Output latent stream",OBS_TEXT_DEFAULT);
    obs_properties_add_bool(p,"publish_tensor","Publish FP32 tensor to other plugins");
    if(denoise){
        obs_properties_add_text(p,"prompt","Prompt",OBS_TEXT_MULTILINE);
        obs_properties_add_int(p,"seed","Seed",0,2147483647,1);
#ifdef SIGHT_HAVE_SD_LATENT_TRANSITIONS
        auto* prompts=obs_properties_add_text(p,"prompt_schedule","Prompt keyframes",OBS_TEXT_MULTILINE);
        obs_property_set_long_description(prompts,"Generated frame index: prompt. Start at zero; plain text for interpolation.");
        auto* seeds=obs_properties_add_text(p,"seed_schedule","Seed keyframes",OBS_TEXT_MULTILINE);
        obs_property_set_long_description(seeds,"Generated frame index: nonnegative seed. Restarts with a fresh stream epoch.");
        obs_properties_add_int(p,"transition_frames","Prompt transition (generated frames)",0,1000,1);
        obs_properties_add_int(p,"seed_blend_frames","Seed transition frames (-1 = prompt)",-1,1000,1);
        auto add_curve=[&](const char* key,const char* label){
            auto* curve=obs_properties_add_list(p,key,label,OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
            obs_property_list_add_int(curve,"Linear",0);obs_property_list_add_int(curve,"Smoothstep",1);
            obs_property_list_add_int(curve,"Ease in",2);obs_property_list_add_int(curve,"Ease out",3);
        };
        add_curve("prompt_curve","Prompt transition curve");add_curve("seed_curve","Seed transition curve");
#endif
        obs_properties_add_int_slider(p,"steps","LCM steps",1,8,1);
        obs_properties_add_float_slider(p,"strength","Noise strength",.01,.93,.01);
    }
    obs_properties_add_text(p,"info","Headless latent stage. Add a decoder with the output stream name to see its result. Upstream encoder must render; intermediate stages do not need rendering.",OBS_TEXT_INFO);
    return p;
}
void*stage_create(obs_data_t*d,obs_source_t*s,bool denoise){
    auto*f=new Stage;f->source=s;f->denoise=denoise;update_base(*f,d,false,true);register_stats(f,s);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_sd_tensor_read_v1(in ptr snapshot, in ptr data, in int capacity, in int max_age_ms, out bool available)",stage_read,f);
    f->thread=std::thread(stage_run,f);return f;
}
void stage_destroy(void*p){auto*f=static_cast<Stage*>(p);f->stop=true;if(f->thread.joinable())f->thread.join();delete f;}

}
struct obs_source_info sight_sd_latent_encoder_filter_info={
    .id="lll.sight.sd_latent_encoder_filter",.type=OBS_SOURCE_TYPE_FILTER,.output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Diffusion Latent Encoder (Experimental)";},.create=encoder_create,.destroy=encoder_destroy,
    .get_defaults=defaults,.get_properties=[](void*p){return props(true,false,static_cast<Encoder*>(p));},.update=[](void*p,obs_data_t*d){update_base(*static_cast<Encoder*>(p),d,true);},.video_render=encoder_render,
};
struct obs_source_info sight_sd_latent_decoder_source_info={
    .id="lll.sight.sd_latent_decoder_source",.type=OBS_SOURCE_TYPE_INPUT,.output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Diffusion Latent Decoder (Experimental)";},.create=decoder_create,.destroy=decoder_destroy,
    .get_width=[](void*p){return static_cast<Decoder*>(p)->width.load();},.get_height=[](void*p){return static_cast<Decoder*>(p)->height.load();},
    .get_defaults=defaults,.get_properties=[](void*p){return props(false,false,static_cast<Decoder*>(p));},.update=[](void*p,obs_data_t*d){update_base(*static_cast<Decoder*>(p),d,false);},.video_render=decoder_render,
};

struct obs_source_info sight_sd_latent_processor_source_info={
    .id="lll.sight.sd_latent_processor_source",.type=OBS_SOURCE_TYPE_INPUT,.output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Diffusion Latent Processor (Experimental)";},
    .create=[](obs_data_t*d,obs_source_t*s){return stage_create(d,s,false);},.destroy=stage_destroy,
    .get_width=[](void*){return 1u;},.get_height=[](void*){return 1u;},
    .get_defaults=[](obs_data_t*d){stage_defaults(d,false);},.get_properties=[](void*p){return stage_props(false,static_cast<Stage*>(p));},
    .update=[](void*p,obs_data_t*d){update_base(*static_cast<Stage*>(p),d,false,true);},.video_render=[](void*,gs_effect_t*){},
};
struct obs_source_info sight_sd_latent_denoiser_source_info={
    .id="lll.sight.sd_latent_denoiser_source",.type=OBS_SOURCE_TYPE_INPUT,.output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Diffusion Latent Denoiser (Experimental)";},
    .create=[](obs_data_t*d,obs_source_t*s){return stage_create(d,s,true);},.destroy=stage_destroy,
    .get_width=[](void*){return 1u;},.get_height=[](void*){return 1u;},
    .get_defaults=[](obs_data_t*d){stage_defaults(d,true);},.get_properties=[](void*p){return stage_props(true,static_cast<Stage*>(p));},
    .update=[](void*p,obs_data_t*d){update_base(*static_cast<Stage*>(p),d,false,true);},.video_render=[](void*,gs_effect_t*){},
};
