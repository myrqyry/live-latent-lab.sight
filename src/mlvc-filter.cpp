#include "common/stream-model-health.hpp"
#include <obs-module.h>
#include <callback/proc.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/bmem.h>
#include <opencv2/imgproc.hpp>
#include "core/mlvc_client.hpp"
#include "core/mlvc_stream.hpp"
#include "core/mlvc_tensor_preview.hpp"
#include "core/mlvc_tensor_bus.hpp"
#include <openssl/evp.h>
#include <fstream>
#include "core/mlvc_temporal.hpp"
#include "core/analysis_capture.hpp"
#include "core/stage_ticket.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace {
using Clock=std::chrono::steady_clock;
sight::mlvc::StreamRegistry& streams(){static sight::mlvc::StreamRegistry registry;return registry;}
uint64_t now_ns(){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());}
struct Runtime {
    std::string config,packaged_worker,packaged_bundle;
    void init();
    bool paths(std::string& worker,std::string& bundle)const;
    bool start(sight::mlvc::Client& client,std::string* model=nullptr)const;
};
std::string model_hash(const std::string& bundle){
    // Only the qualified single-tar bundle layout is accepted for streams.
    std::error_code ec;
    std::filesystem::path file;
    for(const auto& entry:std::filesystem::directory_iterator(bundle,ec)){
        if(ec||!entry.is_regular_file(ec)||entry.path().extension()!=".tar"||!file.empty())return {};
        file=entry.path();
    }
    if(ec||file.empty())return {};
    std::ifstream in(file,std::ios::binary);
    if(!in)return {};
    auto ctx=std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)>(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)return {};
    std::array<char,65536> buf;
    while(in){in.read(buf.data(),buf.size());if(in.gcount()&&EVP_DigestUpdate(ctx.get(),buf.data(),size_t(in.gcount()))!=1)return {};}
    if(!in.eof()||in.bad())return {};
    std::array<unsigned char,32> digest{};unsigned n=0;
    if(EVP_DigestFinal_ex(ctx.get(),digest.data(),&n)!=1||n!=digest.size())return {};
    std::string out;out.reserve(64);
    const char*hex="0123456789abcdef";
    for(auto b:digest){out+=hex[b>>4];out+=hex[b&15];}
    return out;
}

struct Key {
    uint64_t generation=0, sequence=0;
    uint32_t sw=0,sh=0,w=0,h=0;
    bool same_geometry(const Key& b)const {
        return generation==b.generation&&sw==b.sw&&sh==b.sh&&w==b.w&&h==b.h;
    }
};
struct Frame {
    Key key;
    std::string stream_name;
    uint64_t timestamp=0;
    uint32_t qp=22,interval=0,slot=0,key_interval=0,feedback=0,cycle_interval=0;
    sight::mlvc::Command command;
    sight::mlvc::Spatial spatial;
    mlvc_live::Latent latent;
    std::vector<uint8_t> rgba;
    Clock::time_point completed{};
};
struct Filter {
    obs_source_t* source=nullptr;
    Runtime runtime;
    bool encoder_only=false;
    std::string stream_name; // protected by input mutex
    std::atomic<bool> stop{false},busy{false},freeze{false};
    std::atomic<uint64_t> generation{1},failed_generation{0},result_generation{0},last_output_ns{0};
    std::atomic<int> resolution{320},qp{22},interval{0},idle_seconds{30};
    std::atomic<int64_t> worker_pid{0};
    std::atomic<int> reference_slot{0},key_interval{0},feedback{0},cycle_interval{0};
    std::atomic<uint64_t> spatial_settings{(uint64_t(8)<<32)|(uint64_t(50)<<2)};
    std::atomic<uint64_t> manual{0};
    std::atomic<uint32_t> latent_settings{mlvc_live::pack_latent({0,50,0,42})};
    std::atomic<int64_t> latent_frames{0},latent_mode{0},latent_dirty{0};
    std::atomic<int64_t> slot_frames[4]{{-1},{-1},{-1},{-1}};
    std::atomic<int64_t> marks{0},keyframes{0},ignored{0},feedback_frames{0},last_reference{-1};
    std::atomic<float> strength{1};
    std::mutex mutex,out_mutex;
    std::condition_variable wake;
    bool queued=false;
    Frame input,output;
    std::thread worker;
    // Three distinct owners: staged capture, in-flight input, displayed pair.
    gs_texrender_t *capture_source=nullptr,*pending=nullptr,*display=nullptr,*scaled=nullptr;
    gs_stagesurf_t* stage=nullptr;
    gs_texture_t* texture=nullptr;
    gs_effect_t* effect=nullptr;
    sight::StageTicket ticket;
    Key current,shown,pending_key;
    Clock::time_point shown_at{};
    uint64_t next_sequence=0,last_stage_frame=0;
    uint32_t stage_w=0,stage_h=0;
    std::atomic<int64_t> drawn_width{0};
    std::atomic<int64_t> drawn{0},completed{0},staged{0},mapped{0},same_frame{0},ltr{0};
};
std::string absolute_module_file(const char*name){
    char* path=obs_module_file(name);
    if(!path)return {};
    std::error_code ec;
    auto result=std::filesystem::absolute(path,ec);
    bfree(path);
    return ec?std::string{}:result.lexically_normal().string();
}
void Runtime::init(){
    if(const char*env=std::getenv("SIGHT_MLVC_CONFIG"))config=env;
    else if(char*path=obs_module_config_path("mlvc.json")){config=path;bfree(path);}
    packaged_worker=absolute_module_file("mlvc/mlvc-live-worker");
    packaged_bundle=absolute_module_file("mlvc/models");
    const auto managed=absolute_module_file("mlvc-managed/mlvc-live-worker");
    std::error_code ec;
    if(std::filesystem::is_regular_file(managed,ec)){
        packaged_worker=managed;
        if(char* path=obs_module_config_path("models/mlvc")){
            auto absolute=std::filesystem::absolute(path,ec);
            bfree(path);
            if(!ec)packaged_bundle=absolute.string();
        }
        blog(LOG_INFO,"SIGHT_MLVC_MANAGED_PATHS_20261210");
    }
}
bool Runtime::paths(std::string& worker,std::string& bundle)const{
    worker=packaged_worker;bundle=packaged_bundle;
    std::error_code ec;
    if(!config.empty()&&std::filesystem::is_regular_file(config,ec)){
        auto*d=obs_data_create_from_json_file(config.c_str());
        if(!d)return false;
        auto w=std::string(obs_data_get_string(d,"worker"));
        auto b=std::string(obs_data_get_string(d,"bundle"));
        if(!w.empty())worker=w;
        if(!b.empty())bundle=b;
        obs_data_release(d);
    }
    return std::filesystem::path(worker).is_absolute()&&std::filesystem::path(bundle).is_absolute();
}
bool Runtime::start(sight::mlvc::Client& client,std::string* model)const{
    std::string worker,bundle;
    if(!paths(worker,bundle))return false;
    if(model){*model=model_hash(bundle);if(model->empty())return false;}
    return client.start(worker,bundle);
}
void run(Filter*f){
    sight::mlvc::Client client;
    std::unique_ptr<sight::mlvc::StreamPublisher> publisher;
    Key active;
    uint32_t sequence=0;
    sight::mlvc::Temporal temporal;
    std::vector<uint8_t> previous;
    bool dirty=false;
    auto last_work=Clock::now();
    auto close_client=[&]{
        publisher.reset();client.close();active={};sequence=0;temporal={};previous.clear();dirty=false;
        f->latent_dirty=0;f->latent_mode=0;
        for(auto& slot:f->slot_frames)slot=-1;
        f->last_reference=-1;
        f->worker_pid.store(0,std::memory_order_release);
    };
    while(!f->stop){
        Frame r;
        {
            std::unique_lock lock(f->mutex);
            // No graphics-thread teardown. Check inactivity and generation
            // changes on the worker, even when OBS stops rendering entirely.
            if(client.active())
                f->wake.wait_for(lock,std::chrono::milliseconds(100),[&]{return f->stop||f->queued;});
            else
                f->wake.wait(lock,[&]{return f->stop||f->queued;});
            if(f->stop)break;
            if(!f->queued){
                const int seconds=f->idle_seconds.load();
                const bool retire=active.generation!=f->generation.load()||
                    (seconds>0&&Clock::now()-last_work>=std::chrono::seconds(seconds));
                lock.unlock();
                if(retire)close_client();
                continue;
            }
            r=std::move(f->input);f->queued=false;
        }
        auto cancelled=[&]{return f->stop||f->generation.load()!=r.key.generation;};
        if(cancelled()){f->busy=false;continue;}
        if(f->failed_generation==r.key.generation){f->busy=false;continue;}
        try{
            if(!active.same_geometry(r.key)||!client.active()){
                close_client();
                std::string model;
                if(!f->runtime.start(client,f->encoder_only?&model:nullptr))throw std::runtime_error("local MLVC worker/bundle unavailable");
                if(f->encoder_only){
                    publisher=streams().publish(r.stream_name,model);
                    if(!publisher)throw std::runtime_error("invalid or already-owned MLVC stream name");
                }
                active=r.key;
                f->worker_pid.store(client.pid(),std::memory_order_release);
            }
            if(sequence==UINT32_MAX)throw std::runtime_error("MLVC sequence exhausted");
            const auto w=r.key.w,h=r.key.h;
            const size_t pixels=size_t(w)*h;
            cv::Mat i420;
            cv::cvtColor(cv::Mat(int(h),int(w),CV_8UC4,r.rgba.data()),i420,cv::COLOR_RGBA2YUV_I420);
            std::vector<uint8_t> nv12(pixels*3/2);
            const auto*p=i420.ptr<uint8_t>();
            std::memcpy(nv12.data(),p,pixels);
            for(size_t i=0;i<pixels/4;++i){
                nv12[pixels+2*i]=p[pixels+i];
                nv12[pixels+2*i+1]=p[pixels+pixels/4+i];
            }
            ++sequence;
            auto command=temporal.choose(sequence,r.interval,r.slot,r.key_interval,r.command.flags,r.command.slot,r.cycle_interval);
            if(f->encoder_only){
                if(publisher->needs_keyframe())command={mlvc_live::IDR,0};
                sight::mlvc::Packet packet;
                mlvc_live::Request request{mlvc_live::encode_magic,1,sequence,w,h,r.qp,command.flags,command.slot,uint32_t(nv12.size())};
                if(!client.encode(request,nv12,packet,sequence==1?15000:1000,cancelled))
                    throw std::runtime_error("MLVC encoder exchange failed");
                temporal.observe(sequence,command,packet.info,r.cycle_interval);
                if(!cancelled()){
                    if(!publisher->push(std::move(packet),r.timestamp))throw std::runtime_error("MLVC stream rejected packet");
                    f->last_output_ns=now_ns();f->result_generation=r.key.generation;
                    ++f->completed;
                }
                last_work=Clock::now();f->busy=false;continue;
            }
            const bool edit=mlvc_live::active_latent(r.latent);
            // A divergent decoder must return to an independent keyframe
            // before ordinary decoding. Do not restart inference sessions.
            if(dirty&&!edit)command={mlvc_live::IDR,0};
            if(r.command.flags&&command.flags!=r.command.flags)++f->ignored;
            // Feedback uses the prior actual reconstruction, in NV12, and
            // does not change the alpha source or the wire protocol.
            const bool feedback_applied=command.flags!=mlvc_live::IDR&&sequence>1&&
                r.feedback&&previous.size()==nv12.size();
            const auto feedback_cells=feedback_applied?sight::mlvc::blend_spatial(nv12,previous,w,h,r.feedback,r.spatial,sequence):0;
            mlvc_live::Request request{edit?mlvc_live::latent_magic:mlvc_live::magic,1,sequence,w,h,r.qp,
                command.flags|(edit?mlvc_live::pack_latent(r.latent):0u),command.slot,uint32_t(nv12.size())};
            sight::mlvc::Result result;
            if(!client.frame(request,nv12,result,sequence==1?15000:1000,cancelled))
                throw std::runtime_error("MLVC exchange failed");
            temporal.observe(sequence,command,result.info,r.cycle_interval);
            const bool edited=edit&&result.info.frame_type!=0;
            dirty=result.info.frame_type!=0&&(dirty||edited);
            cv::Mat rgba;
            cv::cvtColor(cv::Mat(int(h*3/2),int(w),CV_8UC1,result.nv12.data()),rgba,cv::COLOR_YUV2RGBA_NV12);
            previous=std::move(result.nv12);
            r.rgba.assign(rgba.datastart,rgba.dataend);
            r.completed=Clock::now();
            if(!cancelled()){
                f->last_output_ns=now_ns();f->result_generation=r.key.generation;
                {std::lock_guard lock(f->out_mutex);f->output=std::move(r);}
                for(unsigned i=0;i<4;++i)f->slot_frames[i]=temporal.slots[i];
                if(result.info.frame_type==0){++f->keyframes;f->last_reference=-1;}
                if(command.flags==mlvc_live::MARK&&result.info.frame_type!=0)++f->marks;
                if(result.info.frame_type==2){++f->ltr;f->last_reference=result.info.reference_index;}
                if(feedback_cells)++f->feedback_frames;
                if(edited)++f->latent_frames;
                f->latent_mode=edited?r.latent.mode:0;
                f->latent_dirty=dirty;
                ++f->completed;
            }
        }catch(const std::exception&e){
            close_client();
            if(!cancelled()){
                f->failed_generation=r.key.generation;
                blog(LOG_WARNING,"[Sight/MLVC] %s; dry until reset or resize",e.what());
            }
        }
        last_work=Clock::now();
        f->busy=false;
    }
    close_client();
}
void defaults(obs_data_t*d){
    obs_data_set_default_string(d,"stream_name","MLVC");
    obs_data_set_default_int(d,"resolution",320);
    obs_data_set_default_int(d,"qp",22);
    obs_data_set_default_int(d,"reference_interval",0);
    obs_data_set_default_int(d,"idle_seconds",30);
    obs_data_set_default_int(d,"reference_slot",0);
    obs_data_set_default_int(d,"key_interval",0);
    obs_data_set_default_int(d,"cycle_interval",0);
    obs_data_set_default_int(d,"feedback",0);
    obs_data_set_default_int(d,"feedback_mask",0);
    obs_data_set_default_int(d,"feedback_coverage",50);
    obs_data_set_default_int(d,"feedback_position",0);
    obs_data_set_default_int(d,"feedback_period",0);
    obs_data_set_default_int(d,"feedback_cell",8);
    obs_data_set_default_int(d,"latent_mode",0);
    obs_data_set_default_int(d,"latent_amount",50);
    obs_data_set_default_int(d,"latent_target",0);
    obs_data_set_default_int(d,"latent_seed",42);
    obs_data_set_default_int(d,"tensor_publish",0);
    obs_data_set_default_int(d,"tensor_view",0);
    obs_data_set_default_int(d,"tensor_channel",0);
    obs_data_set_default_double(d,"tensor_range",4.0);
    obs_data_set_default_double(d,"strength",1);
    obs_data_set_default_bool(d,"freeze",false);
}
void update(void*data,obs_data_t*d){
    auto*f=static_cast<Filter*>(data);
    auto size=obs_data_get_int(d,"resolution");
    int resolution=size==960?960:size==640?640:320;
    float strength=float(obs_data_get_double(d,"strength"));
    strength=std::isfinite(strength)?std::clamp(strength,0.f,1.f):0.f;
    if(f->resolution.exchange(resolution)!=resolution||((f->strength.load()>0)!=(strength>0)))
        ++f->generation;
    f->strength=strength;
    f->qp=int(std::clamp<int64_t>(obs_data_get_int(d,"qp"),0,51));
    f->interval=int(std::clamp<int64_t>(obs_data_get_int(d,"reference_interval"),0,120));
    f->reference_slot=int(std::clamp<int64_t>(obs_data_get_int(d,"reference_slot"),0,3));
    f->key_interval=int(std::clamp<int64_t>(obs_data_get_int(d,"key_interval"),0,600));
    f->cycle_interval=int(std::clamp<int64_t>(obs_data_get_int(d,"cycle_interval"),0,600));
    f->feedback=int(std::clamp<int64_t>(obs_data_get_int(d,"feedback"),0,100));
    auto bounded=[&](const char*name,int lo,int hi){return uint64_t(std::clamp<int64_t>(obs_data_get_int(d,name),lo,hi));};
    f->spatial_settings=bounded("feedback_mask",0,3)|(bounded("feedback_coverage",0,100)<<2)|
        (bounded("feedback_position",0,100)<<9)|(bounded("feedback_period",0,600)<<16)|
        (bounded("feedback_cell",1,64)<<32);
    f->latent_settings=mlvc_live::pack_latent({uint32_t(bounded("latent_mode",0,4)),uint32_t(bounded("latent_amount",0,100)),
        uint32_t(bounded("latent_target",0,3)),uint32_t(bounded("latent_seed",0,65535))});
    if(f->encoder_only){
        f->strength=1;
        std::string name=obs_data_get_string(d,"stream_name");
        std::lock_guard lock(f->mutex);
        if(f->stream_name!=name){f->stream_name=std::move(name);++f->generation;}
    }
    f->freeze=!f->encoder_only&&obs_data_get_bool(d,"freeze");
    f->idle_seconds=int(std::clamp<int64_t>(obs_data_get_int(d,"idle_seconds"),0,600));
}
bool reset(obs_properties_t*,obs_property_t*,void*data){
    if(data)++static_cast<Filter*>(data)->generation;
    return false;
}
bool queue_command(Filter*f,uint32_t flags,uint32_t slot){
    if(!f||f->freeze||f->strength<=0||slot>3||
       (flags!=mlvc_live::MARK&&flags!=mlvc_live::RECOVER&&flags!=mlvc_live::IDR))return false;
    const uint64_t generation=f->generation.load();
    // One bounded command mailbox. New explicit action supersedes an old
    // unsubmitted action. Commands from a prior generation are discarded.
    f->manual.store((generation<<8)|(uint64_t(flags)<<2)|slot);
    return true;
}
uint32_t selected_slot(Filter*f){
    // OBS may defer the video-source update callback until the next tick.
    // A properties button runs off the graphics thread and should honor
    // the current settings, not the most recently applied render snapshot.
    auto*d=obs_source_get_settings(f->source);
    if(!d)return uint32_t(f->reference_slot.load());
    const auto slot=uint32_t(std::clamp<int64_t>(obs_data_get_int(d,"reference_slot"),0,3));
    obs_data_release(d);
    return slot;
}
bool mark_reference(obs_properties_t*,obs_property_t*,void*data){
    auto*f=static_cast<Filter*>(data);
    if(f)queue_command(f,mlvc_live::MARK,selected_slot(f));
    return false;
}
bool recover_reference(obs_properties_t*,obs_property_t*,void*data){
    auto*f=static_cast<Filter*>(data);
    if(f)queue_command(f,mlvc_live::RECOVER,selected_slot(f));
    return false;
}
bool force_keyframe(obs_properties_t*,obs_property_t*,void*data){
    queue_command(static_cast<Filter*>(data),mlvc_live::IDR,0);
    return false;
}
sight_stream_health::Snapshot filter_health(Filter*);
obs_properties_t*properties(void*data){
    auto*p=obs_properties_create();
    sight_stream_health::add<Filter,filter_health>(p,static_cast<Filter*>(data));
    auto*r=obs_properties_add_list(p,"resolution","Codec resolution",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(r,"320 × 180 (Fast)",320);
    obs_property_list_add_int(r,"640 × 360",640);
    obs_property_list_add_int(r,"960 × 540 (Heavy)",960);
    obs_properties_add_int_slider(p,"qp","Compression QP",0,51,1);
    auto*i=obs_properties_add_int_slider(p,"reference_interval","Old reference interval (frames)",0,120,1);
    obs_property_set_long_description(i,"0 = off. Repeatedly recover from the selected saved reference, when available.");
    auto*slot=obs_properties_add_list(p,"reference_slot","Reference slot",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(slot,"0 — Initial keyframe / saved reference",0);
    for(int n=1;n<4;++n){auto label=std::to_string(n)+" — Saved reference";obs_property_list_add_int(slot,label.c_str(),n);}
    obs_properties_add_button2(p,"mark_reference","Store next frame in selected slot",mark_reference,data);
    obs_properties_add_button2(p,"recover_reference","Recover from selected slot",recover_reference,data);
    obs_properties_add_button2(p,"force_keyframe","Force fresh keyframe",force_keyframe,data);
    auto*cycle=obs_properties_add_int_slider(p,"cycle_interval","Automatic reference cycle (frames)",0,600,1);
    obs_property_set_long_description(cycle,"0 = off. Store a new anchor in slots 1–3 in turn, recover it after N processed frames, then advance. Overrides automatic repeat; manual actions and keyframes take priority.");
    auto*keys=obs_properties_add_int_slider(p,"key_interval","Keyframe interval (processed frames)",0,600,1);
    obs_property_set_long_description(keys,"0 = no scheduled keyframes. Scheduled or forced keyframes clear saved references and omit feedback for that frame.");
    auto*feedback=obs_properties_add_int_slider(p,"feedback","Reconstruction feedback (%)",0,100,1);
    obs_property_set_long_description(feedback,"Blend previous decoded NV12 into the next encoder input. 100% recursively re-encodes the previous reconstruction. Alpha stays aligned with the current captured frame.");
    auto*mask=obs_properties_add_list(p,"feedback_mask","Feedback pattern",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(mask,"Whole image",0);
    obs_property_list_add_int(mask,"Vertical band",1);
    obs_property_list_add_int(mask,"Horizontal band",2);
    obs_property_list_add_int(mask,"Checkerboard",3);
    auto*coverage=obs_properties_add_int_slider(p,"feedback_coverage","Band coverage (%)",0,100,1);
    obs_property_set_long_description(coverage,"Width or height of the band; ignored for whole image and checkerboard.");
    auto*position=obs_properties_add_int_slider(p,"feedback_position","Pattern offset (%)",0,100,1);
    obs_property_set_long_description(position,"Starting edge, wrapping at the image boundary; ignored for whole image.");
    auto*period=obs_properties_add_int_slider(p,"feedback_period","Pattern travel period (frames)",0,600,1);
    obs_property_set_long_description(period,"0 = stationary. Otherwise one wrapped traversal per N processed codec frames.");
    auto*cell=obs_properties_add_int_slider(p,"feedback_cell","Checker tile size (2-pixel cells)",1,64,1);
    obs_property_set_long_description(cell,"Only used by checkerboard; tile size is measured at codec resolution.");
    auto*latent=obs_properties_add_list(p,"latent_mode","Neural latent effect",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(latent,"Off",0);
    obs_property_list_add_int(latent,"Channel suppression",1);
    obs_property_list_add_int(latent,"Spatial displacement",2);
    obs_property_list_add_int(latent,"Quantization distortion",3);
    obs_property_list_add_int(latent,"Temporal feature retention",4);
    auto*amount=obs_properties_add_int_slider(p,"latent_amount","Latent amount (%)",0,100,1);
    obs_property_set_long_description(amount,"Decoder-only edits. Disabling resets codec history with a fresh keyframe. Requires the latent-capable private runtime.");
    auto*target=obs_properties_add_list(p,"latent_target","Latent tensor",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(target,"Both residual tensors",0);
    obs_property_list_add_int(target,"Residual tensor 0",1);
    obs_property_list_add_int(target,"Residual tensor 1",2);
    obs_property_list_add_int(target,"Hyperlatent (z)",3);
    obs_property_set_long_description(target,"Feature retention always targets the temporal reference feature, regardless of tensor selection.");
    obs_properties_add_int(p,"latent_seed","Channel offset seed",0,65535,1);
    obs_properties_add_bool(p,"freeze","Freeze reconstructed frame");
    auto*idle=obs_properties_add_int_slider(p,"idle_seconds","Unload inactive model after (seconds)",0,600,1);
    obs_property_set_long_description(idle,"0 = keep loaded. Inactive or frozen output releases the inference process; resuming starts a new codec history.");
    obs_properties_add_float_slider(p,"strength","Strength",0,1,.01);
    obs_properties_add_button2(p,"reset","Reset codec / retry",reset,data);
    obs_properties_add_text(p,"backend","Experimental native MLVC: 16:9 SDR input, frame-locked output. Missing or failed local worker passes through.",OBS_TEXT_INFO);
    return p;
}
sight_stream_health::Snapshot filter_health(Filter*f){
    const auto gen=f->generation.load();
    const auto stamp=f->last_output_ns.load(),now=now_ns();
    std::string stream;
    {std::lock_guard guard(f->mutex);stream=f->stream_name;}
    const bool failed=f->failed_generation==gen;
    return {!failed&&f->result_generation==gen&&f->generation==gen&&stamp!=0&&now>=stamp,
        f->worker_pid>0,failed,now>=stamp?(now-stamp)/1000000:0,"Local MLVC worker",std::move(stream)};
}
void stats(void*data,calldata_t*d){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(d,"drawn",f->drawn.load());calldata_set_int(d,"completed",f->completed.load());
    calldata_set_int(d,"staged",f->staged.load());calldata_set_int(d,"mapped",f->mapped.load());
    calldata_set_int(d,"same_frame",f->same_frame.load());calldata_set_int(d,"ltr",f->ltr.load());
    calldata_set_int(d,"failed",f->failed_generation==f->generation?1:0);
    calldata_set_int(d,"width",f->drawn.load()?f->drawn_width.load():0);
}
void worker_stats(void*data,calldata_t*d){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(d,"pid",f->worker_pid.load(std::memory_order_acquire));
}
void reference_stats(void*data,calldata_t*d){
    auto*f=static_cast<Filter*>(data);
    for(unsigned i=0;i<4;++i){
        const auto key="slot"+std::to_string(i);
        calldata_set_int(d,key.c_str(),f->slot_frames[i].load());
    }
    calldata_set_int(d,"marks",f->marks.load());calldata_set_int(d,"keyframes",f->keyframes.load());
    calldata_set_int(d,"ignored",f->ignored.load());calldata_set_int(d,"feedback_frames",f->feedback_frames.load());
    calldata_set_int(d,"last_reference",f->last_reference.load());
}
void reference_command(void*data,calldata_t*d){
    auto flags=calldata_int(d,"command"),slot=calldata_int(d,"slot");
    const bool accepted=flags>=0&&flags<=4&&slot>=0&&slot<=3&&
        queue_command(static_cast<Filter*>(data),uint32_t(flags),uint32_t(slot));
    calldata_set_bool(d,"accepted",accepted);
}
void latent_stats(void*data,calldata_t*d){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(d,"frames",f->latent_frames.load());calldata_set_int(d,"mode",f->latent_mode.load());
    calldata_set_int(d,"dirty",f->latent_dirty.load());
}
void stream_encoder_stats(void*data,calldata_t*d){
    auto*f=static_cast<Filter*>(data);
    calldata_set_int(d,"frames",f->completed.load());
    calldata_set_int(d,"drawn",0);
    calldata_set_int(d,"failed",f->failed_generation==f->generation?1:0);
}
void*create_common(obs_data_t*d,obs_source_t*s,bool encoder){
    auto*f=new Filter;f->source=s;f->encoder_only=encoder;f->runtime.init();
    update(f,d);
    obs_enter_graphics();
    if(!encoder)if(char*path=obs_module_file("sight-mlvc.effect")){
        char*errors=nullptr;f->effect=gs_effect_create_from_file(path,&errors);
        if(errors){blog(LOG_WARNING,"[Sight/MLVC] %s",errors);bfree(errors);}bfree(path);
    }
    obs_leave_graphics();
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_stats_v1(out int drawn, out int completed, out int staged, out int mapped, out int same_frame, out int ltr, out int failed, out int width)",stats,f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_worker_v1(out int pid)",worker_stats,f);
    proc_handler_add(obs_source_get_proc_handler(s),sight_stream_health::signature,[](void*p,calldata_t*d){
        sight_stream_health::write(filter_health(static_cast<Filter*>(p)),d);
    },f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_reference_stats_v1(out int slot0, out int slot1, out int slot2, out int slot3, out int marks, out int keyframes, out int ignored, out int feedback_frames, out int last_reference)",reference_stats,f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_reference_command_v1(in int command, in int slot, out bool accepted)",reference_command,f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_latent_stats_v1(out int frames, out int mode, out int dirty)",latent_stats,f);
    if(encoder)proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_stream_stats_v1(out int frames, out int drawn, out int failed)",stream_encoder_stats,f);
    f->worker=std::thread(run,f);
    return f;
}
void*create(obs_data_t*d,obs_source_t*s){return create_common(d,s,false);}
void*create_encoder(obs_data_t*d,obs_source_t*s){return create_common(d,s,true);}
sight_stream_health::Snapshot filter_health(Filter*);
obs_properties_t*encoder_properties(void*data){
    auto*p=obs_properties_create();
    sight_stream_health::add<Filter,filter_health>(p,static_cast<Filter*>(data));
    obs_properties_add_text(p,"stream_name","Stream name",OBS_TEXT_DEFAULT);
    auto*r=obs_properties_add_list(p,"resolution","Codec resolution",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    for(int w:{320,640,960}){auto label=std::to_string(w)+" × "+std::to_string(w*9/16);obs_property_list_add_int(r,label.c_str(),w);}
    obs_properties_add_int_slider(p,"qp","Compression QP",0,51,1);
    obs_properties_add_int_slider(p,"key_interval","Keyframe interval (frames)",0,600,1);
    obs_properties_add_int_slider(p,"cycle_interval","Automatic reference cycle (frames)",0,600,1);
    obs_properties_add_int_slider(p,"idle_seconds","Unload inactive model after (seconds)",0,600,1);
    obs_properties_add_button2(p,"reset","Reset encoder / retry",reset,data);
    obs_properties_add_text(p,"info","Publishes opaque 16:9 SDR MLVC video. Original source passes through unchanged. Add one or more Neural Video Decoder sources with the same stream name.",OBS_TEXT_INFO);
    return p;
}
void destroy(void*data){
    auto*f=static_cast<Filter*>(data);
    {std::lock_guard lock(f->mutex);f->stop=true;}
    f->wake.notify_all();if(f->worker.joinable())f->worker.join();
    obs_enter_graphics();
    for(auto*t:{f->capture_source,f->pending,f->display,f->scaled})if(t)gs_texrender_destroy(t);
    if(f->stage)gs_stagesurface_destroy(f->stage);
    if(f->texture)gs_texture_destroy(f->texture);
    if(f->effect)gs_effect_destroy(f->effect);
    obs_leave_graphics();
    delete f;
}
bool capture(Filter*f,obs_source_t*target,const Key& k){
    if(!f->capture_source)f->capture_source=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->scaled)f->scaled=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->capture_source||!f->scaled)return false;
    gs_texrender_reset(f->capture_source);
    if(!gs_texrender_begin(f->capture_source,k.sw,k.sh))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(k.sw),0,float(k.sh),-100,100);
    vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
    gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
    sight_draw_analysis_source(target);
    gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->capture_source);
    auto*tex=gs_texrender_get_texture(f->capture_source);
    if(!tex)return false;
    gs_texrender_reset(f->scaled);
    if(!gs_texrender_begin(f->scaled,k.w,k.h))return false;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(k.w),0,float(k.h),-100,100);
    gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
    auto*base=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if(base){
        gs_effect_set_texture(gs_effect_get_param_by_name(base,"image"),tex);
        while(gs_effect_loop(base,"Draw"))gs_draw_sprite(tex,0,k.w,k.h);
    }
    gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->scaled);
    return base&&gs_texrender_get_texture(f->scaled);
}
void render(void*data,gs_effect_t*){
    auto*f=static_cast<Filter*>(data);
    auto*target=obs_filter_get_target(f->source);
    auto dry=[&]{f->drawn=0;obs_source_skip_video_filter(f->source);};
    if(!target||!obs_filter_get_parent(f->source)||(!f->encoder_only&&!f->effect)||f->strength<=0){dry();return;}
    const auto sw=obs_source_get_base_width(target),sh=obs_source_get_base_height(target);
    const enum gs_color_space preferred=GS_CS_SRGB;
    if(!sw||!sh||sw>4096||sh>2160||uint64_t(sw)*9!=uint64_t(sh)*16||
       gs_get_color_space()!=GS_CS_SRGB||obs_source_get_color_space(target,1,&preferred)!=GS_CS_SRGB){
        if(f->current.sw){++f->generation;f->current={};f->shown={};f->ticket.clear();}
        dry();return;
    }
    const auto w=uint32_t(f->resolution.load()),h=w*9/16;
    Key k{f->generation.load(),0,sw,sh,w,h};
    if(!f->current.same_geometry(k)){
        // Invalidate queued or in-flight work on geometry change.
        if(f->current.generation==k.generation&&f->current.sw){
            k.generation=++f->generation;
        }
        f->current=k;f->shown={};f->ticket.clear();f->pending_key={};
    }
    if(f->failed_generation==k.generation){dry();return;}
    const auto idle=!f->busy.load();
    bool out_access=false;
    {
        Frame r;
        {std::unique_lock lock(f->out_mutex,std::try_to_lock);
            out_access=lock.owns_lock();if(out_access&&!f->output.rgba.empty())r=std::move(f->output);}
        if(!r.rgba.empty()&&r.key.same_geometry(k)&&f->generation==k.generation&&r.key.sequence==f->pending_key.sequence&&
           r.rgba.size()==size_t(w)*h*4){
            if(!f->texture||gs_texture_get_width(f->texture)!=w||gs_texture_get_height(f->texture)!=h){
                if(f->texture)gs_texture_destroy(f->texture);
                f->texture=gs_texture_create(w,h,GS_RGBA,1,nullptr,GS_DYNAMIC);
            }
            if(f->texture){
                gs_texture_set_image(f->texture,r.rgba.data(),w*4,false);
                std::swap(f->pending,f->display);f->shown=r.key;f->shown_at=r.completed;
            }
        }
    }
    const auto now=Clock::now();
    const auto frame=obs_get_video_frame_time();
    const bool hold=f->freeze&&f->shown.same_geometry(k)&&f->texture&&f->display;
    auto action=f->ticket.action(frame,k.generation,sw,sh,now);
    if(hold||action==sight::StageAction::Discard){f->ticket.clear();}
    else if(action==sight::StageAction::Read&&idle&&out_access){
        if(frame==f->ticket.video_frame)++f->same_frame;
        const auto timestamp=f->ticket.video_frame;
        f->ticket.clear();
        uint8_t*bytes=nullptr;uint32_t pitch=0;
        if(f->stage&&gs_stagesurface_map(f->stage,&bytes,&pitch)){
            Frame r;r.key=k;r.qp=uint32_t(f->qp.load());r.interval=uint32_t(f->interval.load());
            if(bytes&&pitch>=w*4){
                r.rgba.resize(size_t(w)*h*4);
                for(uint32_t y=0;y<h;++y)std::memcpy(r.rgba.data()+size_t(y)*w*4,bytes+size_t(y)*pitch,w*4);
            }
            gs_stagesurface_unmap(f->stage);++f->mapped;
            if(!r.rgba.empty()){
                std::unique_lock lock(f->mutex,std::try_to_lock);
                if(lock&&!f->queued&&!f->busy&&f->generation==k.generation){
                    r.key.sequence=++f->next_sequence;f->pending_key=r.key;
                    if(!f->encoder_only)std::swap(f->capture_source,f->pending);
                    else {r.stream_name=f->stream_name;r.timestamp=timestamp;}
                    r.slot=uint32_t(f->reference_slot.load());r.key_interval=uint32_t(f->key_interval.load());
                    r.feedback=uint32_t(f->feedback.load());r.cycle_interval=uint32_t(f->cycle_interval.load());
                    r.latent=mlvc_live::latent_from(f->latent_settings.load());
                    const auto spatial=f->spatial_settings.load();
                    r.spatial={uint32_t(spatial&3),uint32_t((spatial>>2)&127),uint32_t((spatial>>9)&127),
                               uint32_t((spatial>>16)&1023),uint32_t((spatial>>32)&127)};
                    const auto command=f->manual.exchange(0);
                    if((command>>8)==k.generation)r.command={uint32_t((command>>2)&63),uint32_t(command&3)};
                    f->input=std::move(r);f->queued=true;f->busy=true;
                    lock.unlock();f->wake.notify_one();
                }
            }
        }
    }
    if(!hold&&!f->ticket.pending&&f->generation==k.generation&&
       f->failed_generation!=k.generation&&frame!=f->last_stage_frame){
        if(!f->stage||f->stage_w!=w||f->stage_h!=h){
            if(f->stage)gs_stagesurface_destroy(f->stage);
            f->stage=gs_stagesurface_create(w,h,GS_RGBA);f->stage_w=w;f->stage_h=h;
        }
        if(f->stage&&capture(f,target,k)){
            gs_stage_texture(f->stage,gs_texrender_get_texture(f->scaled));
            f->ticket.begin(frame,k.generation,sw,sh,w,h,now);
            f->last_stage_frame=frame;++f->staged;
        }
    }
    if(f->encoder_only){dry();return;}
    auto*original=f->display?gs_texrender_get_texture(f->display):nullptr;
    if(!original||!f->texture||!f->shown.same_geometry(k)||f->generation!=k.generation||
       f->failed_generation==k.generation||(!hold&&now-f->shown_at>std::chrono::milliseconds(500))){dry();return;}
    gs_effect_set_texture(gs_effect_get_param_by_name(f->effect,"image"),original);
    gs_effect_set_texture(gs_effect_get_param_by_name(f->effect,"reconstruction"),f->texture);
    gs_effect_set_float(gs_effect_get_param_by_name(f->effect,"strength"),f->strength.load());
    while(gs_effect_loop(f->effect,"Draw"))gs_draw_sprite(original,0,sw,sh);
    f->drawn_width=w;f->drawn=int64_t(f->shown.sequence);
}
const char*name(void*){return "lll.sight Neural Video Codec (Experimental)";}
}
struct obs_source_info sight_mlvc_filter_info={
    .id="lll.sight.mlvc_filter",.type=OBS_SOURCE_TYPE_FILTER,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=name,.create=create,.destroy=destroy,.get_defaults=defaults,
    .get_properties=properties,.update=update,.video_render=render,
};

struct obs_source_info sight_mlvc_encoder_filter_info={
    .id="lll.sight.mlvc_encoder_filter",.type=OBS_SOURCE_TYPE_FILTER,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Neural Video Encoder (Experimental)";},
    .create=create_encoder,.destroy=destroy,.get_defaults=defaults,
    .get_properties=encoder_properties,.update=update,.video_render=render,
};

namespace {
struct DecoderImage {
    std::vector<uint8_t> rgba;
    uint32_t w=0,h=0,seq=0;
    uint64_t generation=0,presentation=0,completed_ns=0;
    uint32_t view=0;
};
struct Decoder {
    Runtime runtime;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> generation{1},demand{0},presentation{1},last_output_ns{0};
    std::atomic<uint32_t> edit{mlvc_live::pack_latent({0,50,0,42})},w{320},h{180};
    std::atomic<int> idle{30};
    std::atomic<uint32_t> preview{0};
    std::atomic<uint64_t> publish_config{0},tensor_demand{0};
    sight::mlvc::TensorBus tensor_bus;
    std::atomic<int64_t> shown_view{0};
    std::atomic<int64_t> pid{0},frames{0},edited{0},dirty{0},drawn{0},failed{0};
    std::atomic<bool> online{false};
    std::mutex settings_mutex,image_mutex;
    std::string name;
    DecoderImage image;
    std::thread worker;
    gs_texture_t* texture=nullptr;
    uint64_t shown_generation=0,shown_presentation=0,shown_at=0;
    uint32_t shown_sequence=0,shown_preview=0;
};
void decoder_run(Decoder*f){
    sight::mlvc::Client client;
    std::unique_ptr<sight::mlvc::StreamSubscriber> subscriber;
    uint64_t generation=0,publication_config=0;
    uint32_t epoch=0,seq=0;
    bool dirty=false,paused=false;
    std::string name,model,worker,bundle;
    auto retry=Clock::now();
    auto blank=[&]{f->online=false;++f->presentation;f->tensor_bus.clear();};
    auto close=[&]{
        blank();client.close();subscriber.reset();f->pid=0;f->dirty=0;
        dirty=false;epoch=seq=0;
    };
    while(!f->stop){
        auto g=f->generation.load();
        if(g!=generation){
            close();generation=g;f->failed=0;model.clear();retry=Clock::now();
            std::lock_guard lock(f->settings_mutex);name=f->name;
        }
        const auto pub_config=f->publish_config.load();
        if(pub_config!=publication_config){f->tensor_bus.clear();publication_config=pub_config;}
        const uint32_t pub_kind=pub_config&7;
        auto last=f->demand.load();
        const auto requested=pub_kind?f->tensor_demand.load():0;
        const auto now=now_ns();
        last=std::max(last,requested);
        auto elapsed=last&&now>=last?now-last:UINT64_MAX;
        if(elapsed>250000000){
            paused=true;
            const int seconds=f->idle.load();
            if(seconds>0&&elapsed>=uint64_t(seconds)*1000000000&&client.active())close();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));continue;
        }
        if(paused){if(subscriber){subscriber->resync();blank();seq=0;}paused=false;}
        auto cancelled=[&]{return f->stop||f->generation!=g;};
        try{
            if(!subscriber){
                if(Clock::now()<retry){std::this_thread::sleep_for(std::chrono::milliseconds(20));continue;}
                retry=Clock::now()+std::chrono::milliseconds(200);
                if(model.empty()){
                    if(!f->runtime.paths(worker,bundle)||(model=model_hash(bundle)).empty()){
                        f->failed=1;continue;
                    }
                }
                subscriber=streams().subscribe(name,model);
                if(!subscriber){std::this_thread::sleep_for(std::chrono::milliseconds(20));continue;}
                f->failed=0;
            }
            auto read=subscriber->poll();
            if(read.closed){close();continue;}
            auto edit=mlvc_live::latent_from(f->edit.load());
            if(dirty&&!mlvc_live::active_latent(edit)&&(!read.frame||read.frame->packet.info.frame_type!=0)){
                subscriber->resync();blank();dirty=false;
                // Keep the child but start an independent epoch on the next IDR.
                seq=0;continue;
            }
            if(!read.frame){std::this_thread::sleep_for(std::chrono::milliseconds(5));continue;}
            if(!client.active()){
                if(!client.start(worker,bundle))throw std::runtime_error("decoder worker unavailable");
                f->pid=client.pid();
            }
            if(read.reset||!seq){
                blank();
                if(epoch==UINT32_MAX)throw std::runtime_error("decoder epoch exhausted");
                ++epoch;seq=0;
            }
            const auto& packet=read.frame->packet;
            sight::mlvc::TensorResult result;
            const auto preview=f->preview.load();
            const uint32_t kind=preview&7;
            const bool export_live=pub_kind&&requested&&now>=requested&&now-requested<=250000000;
            const auto mask=(kind?1u<<(kind-1):0u)|(export_live?1u<<(pub_kind-1):0u);
            ++seq;
            const bool ok=mask?client.decode_tensors(packet,epoch,seq,edit,result,seq==1?15000:1000,cancelled,mask):
                client.decode(packet,epoch,seq,edit,result,seq==1?15000:1000,cancelled);
            if(!ok)throw std::runtime_error("decoder exchange failed");
            const bool edited=mlvc_live::active_latent(edit)&&result.info.frame_type!=0;
            dirty=result.info.frame_type!=0&&(dirty||edited);
            auto w=result.info.width,h=result.info.height;
            DecoderImage image;image.w=w;image.h=h;image.seq=packet.info.sequence;image.generation=g;image.presentation=f->presentation.load();image.completed_ns=now_ns();image.view=preview;
            if(kind){
                auto view=std::find_if(result.tensors.begin(),result.tensors.end(),[&](const auto& t){return t.header.kind==kind;});
                if(view==result.tensors.end()||!sight::mlvc::preview_tensor(*view,(preview>>3)&127,float(preview>>16)/100.f,w,h,image.rgba))
                    throw std::runtime_error("invalid preview tensor");
            }else{
                cv::Mat rgba;
                cv::cvtColor(cv::Mat(int(h*3/2),int(w),CV_8UC1,result.nv12.data()),rgba,cv::COLOR_YUV2RGBA_NV12);
                image.rgba.assign(rgba.datastart,rgba.dataend);
            }
            if(!cancelled()){
                if(export_live&&f->publish_config.load()==pub_config){
                    auto it=std::find_if(result.tensors.begin(),result.tensors.end(),[&](const auto&t){return t.header.kind==pub_kind;});
                    if(it==result.tensors.end()||it->bytes.size()>SIGHT_TENSOR_MAX_BYTES)
                        throw std::runtime_error("invalid publication tensor");
                    auto snapshot=std::make_shared<sight::mlvc::TensorPublication>();
                    auto& m=snapshot->meta;const auto& t=it->header;
                    m.abi_version=SIGHT_TENSOR_ABI_V1;m.struct_size=sizeof(m);
                    m.kind=t.kind;m.dtype=t.dtype;m.channels=t.channels;m.height=t.height;m.width=t.width;m.bytes=t.bytes;
                    m.source_width=w;m.source_height=h;m.source_epoch=packet.info.epoch;m.source_sequence=packet.info.sequence;
                    m.frame_type=packet.info.frame_type;m.frame_index=packet.info.frame_index;m.reference_index=packet.info.reference_index;m.qp=packet.qp;m.dirty=dirty;
                    m.sequence=uint64_t(f->frames.load())+1;m.continuity=image.presentation;m.capture_ns=read.frame->timestamp_ns;m.published_ns=now_ns();
                    std::memcpy(m.model_sha256,model.data(),std::min(model.size(),sizeof(m.model_sha256)-1));
                    std::memcpy(m.stream_name,name.data(),std::min(name.size(),sizeof(m.stream_name)-1));
                    snapshot->generation=g;snapshot->presentation=image.presentation;snapshot->configuration=pub_config;
                    snapshot->data=std::move(it->bytes);f->tensor_bus.publish(std::move(snapshot));
                }
                {std::lock_guard lock(f->image_mutex);f->image=std::move(image);}
                f->w=w;f->h=h;f->dirty=dirty;if(edited)++f->edited;
                f->last_output_ns=now_ns();++f->frames;f->failed=0;f->online=true;
            }
        }catch(const std::exception&e){
            blank();client.close();f->pid=0;dirty=false;f->dirty=0;epoch=seq=0;
            if(subscriber)subscriber->resync();
            if(!cancelled())f->failed=1;
            retry=Clock::now()+std::chrono::seconds(1);
            // Backoff is bounded and cancellation remains responsive.
            for(int i=0;i<50&&!cancelled();++i)std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    close();
}
void decoder_update(void*data,obs_data_t*d){
    auto*f=static_cast<Decoder*>(data);
    auto bounded=[&](const char*name,int lo,int hi){return uint32_t(std::clamp<int64_t>(obs_data_get_int(d,name),lo,hi));};
    f->edit=mlvc_live::pack_latent({bounded("latent_mode",0,4),bounded("latent_amount",0,100),bounded("latent_target",0,3),bounded("latent_seed",0,65535)});
    f->idle=int(bounded("idle_seconds",0,600));
    const auto publish=bounded("tensor_publish",0,6);
    auto old=f->publish_config.load();
    if((old&7)!=publish){f->tensor_demand=0;f->publish_config=((old&~uint64_t(7))+8)|publish;}
    auto range=obs_data_get_double(d,"tensor_range");
    if(!std::isfinite(range))range=4;
    const auto view=bounded("tensor_view",0,6);
    f->preview=view?view|(bounded("tensor_channel",0,95)<<3)|
        (uint32_t(std::lround(std::clamp(range,0.01,100.0)*100))<<16):0;
    std::string name=obs_data_get_string(d,"stream_name");
    std::lock_guard lock(f->settings_mutex);
    if(f->name!=name){f->name=std::move(name);++f->generation;f->online=false;}
}
bool decoder_reset(obs_properties_t*,obs_property_t*,void*data){
    auto*f=static_cast<Decoder*>(data);if(f){++f->generation;f->online=false;}return false;
}
sight_stream_health::Snapshot decoder_health(Decoder*);
obs_properties_t*decoder_properties(void*data){
    auto*p=obs_properties_create();
    sight_stream_health::add<Decoder,decoder_health>(p,static_cast<Decoder*>(data));
    auto*list=obs_properties_add_list(p,"stream_name","Stream name",OBS_COMBO_TYPE_EDITABLE,OBS_COMBO_FORMAT_STRING);
    for(const auto&name:streams().names())obs_property_list_add_string(list,name.c_str(),name.c_str());
    auto*m=obs_properties_add_list(p,"latent_mode","Neural latent effect",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    for(const auto& item:std::array<const char*,5>{"Off","Channel suppression","Spatial displacement","Quantization distortion","Temporal feature retention"})
        obs_property_list_add_int(m,item,obs_property_list_item_count(m));
    obs_properties_add_int_slider(p,"latent_amount","Latent amount (%)",0,100,1);
    auto*t=obs_properties_add_list(p,"latent_target","Latent tensor",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    for(const auto& item:std::array<const char*,4>{"Both residual tensors","Residual tensor 0","Residual tensor 1","Hyperlatent (z)"})
        obs_property_list_add_int(t,item,obs_property_list_item_count(t));
    obs_properties_add_int(p,"latent_seed","Channel offset seed",0,65535,1);
    auto*publish=obs_properties_add_list(p,"tensor_publish","Publish tensor to other plugins",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    for(const auto* item:{"Off","Hyperlatent z","Residual y0","Residual y1","Input reference features","Output reference features","Shifted quantization index"})
        obs_property_list_add_int(publish,item,obs_property_list_item_count(publish));
    obs_property_set_long_description(publish,"Opt-in read-only tensor access. An active external reader can keep this decoder running even when not visible. No extra export if nobody reads.");
    auto*view=obs_properties_add_list(p,"tensor_view","Output view",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    for(const auto* item:{"Reconstructed video","Hyperlatent z","Residual y0","Residual y1","Input reference features","Output reference features","Shifted quantization index"})
        obs_property_list_add_int(view,item,obs_property_list_item_count(view));
    auto*channel=obs_properties_add_int_slider(p,"tensor_channel","Tensor channel",0,95,1);
    obs_property_set_long_description(channel,"Clamped to the selected tensor's actual channel count.");
    auto*range=obs_properties_add_float_slider(p,"tensor_range","Tensor display range (±)",0.01,100,0.01);
    obs_property_set_long_description(range,"Fixed signed scale: negative blue, zero gray, positive orange. Nearest-neighbor visualization of actual tensor cells. Requires tensor-capable V5 worker.");
    obs_properties_add_int_slider(p,"idle_seconds","Unload inactive model after (seconds)",0,600,1);
    obs_properties_add_button2(p,"reset","Reconnect / retry",decoder_reset,data);
    obs_properties_add_text(p,"info","Decodes a named local MLVC stream at codec resolution. Opaque output; transparent while disconnected. Each decoder has independent latent effects.",OBS_TEXT_INFO);
    return p;
}
sight_stream_health::Snapshot decoder_health(Decoder*f){
    const auto stamp=f->last_output_ns.load(),now=now_ns();
    std::string name;
    {std::lock_guard guard(f->settings_mutex);name=f->name;}
    return {f->online&&stamp!=0&&now>=stamp,f->pid>0,f->failed>0,
        now>=stamp?(now-stamp)/1000000:0,"Local MLVC worker",std::move(name)};
}
void decoder_stats(void*data,calldata_t*d){
    auto*f=static_cast<Decoder*>(data);
    calldata_set_int(d,"frames",f->frames.load());calldata_set_int(d,"edited",f->edited.load());
    calldata_set_int(d,"dirty",f->dirty.load());calldata_set_int(d,"drawn",f->drawn.load());
    calldata_set_int(d,"failed",f->failed.load());
    calldata_set_int(d,"view",f->shown_view.load());
}
void decoder_pid(void*data,calldata_t*d){calldata_set_int(d,"pid",static_cast<Decoder*>(data)->pid.load());}
void decoder_tensor_read(void*data,calldata_t*args){
    auto*f=static_cast<Decoder*>(data);
    calldata_set_bool(args,"available",false);
    void* ptr=nullptr;void* bytes=nullptr;long long kind=0,capacity=0,age=0;
    if(!calldata_get_ptr(args,"snapshot",&ptr)||!ptr)return;
    auto& out=*static_cast<sight_tensor_v1*>(ptr);
    if(out.abi_version!=SIGHT_TENSOR_ABI_V1||out.struct_size!=sizeof(out))return;
    out={};out.abi_version=SIGHT_TENSOR_ABI_V1;out.struct_size=sizeof(out);
    if(!calldata_get_ptr(args,"data",&bytes)||!bytes||
       !calldata_get_int(args,"capacity",&capacity)||capacity<1||capacity>SIGHT_TENSOR_MAX_BYTES||
       !calldata_get_int(args,"kind",&kind)||kind<1||kind>6||
       !calldata_get_int(args,"max_age_ms",&age)||age<1||age>1000)return;
    const auto config=f->publish_config.load();
    if((config&7)!=uint64_t(kind))return;
    const auto g=f->generation.load(),p=f->presentation.load(),now=now_ns();
    f->tensor_demand=now;
    if(!f->online)return;
    const bool ok=f->tensor_bus.read(out,bytes,size_t(capacity),uint32_t(kind),g,p,now,uint64_t(age)*1000000,config);
    if(!ok||!f->online||f->generation!=g||f->presentation!=p||f->publish_config!=config){
        out.sequence=0;return;
    }
    calldata_set_bool(args,"available",true);
}
void*decoder_create(obs_data_t*d,obs_source_t*s){
    auto*f=new Decoder;f->runtime.init();decoder_update(f,d);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_stream_stats_v1(out int frames, out int drawn, out int edited, out int dirty, out int failed, out int view)",decoder_stats,f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_mlvc_worker_v1(out int pid)",decoder_pid,f);
    proc_handler_add(obs_source_get_proc_handler(s),sight_stream_health::signature,[](void*p,calldata_t*d){
        sight_stream_health::write(decoder_health(static_cast<Decoder*>(p)),d);
    },f);
    proc_handler_add(obs_source_get_proc_handler(s),"void sight_tensor_read_v1(in ptr snapshot, in ptr data, in int capacity, in int kind, in int max_age_ms, out bool available)",decoder_tensor_read,f);
    f->worker=std::thread(decoder_run,f);return f;
}
void decoder_destroy(void*data){
    auto*f=static_cast<Decoder*>(data);f->stop=true;
    if(f->worker.joinable())f->worker.join();
    obs_enter_graphics();if(f->texture)gs_texture_destroy(f->texture);obs_leave_graphics();delete f;
}
void decoder_render(void*data,gs_effect_t*){
    auto*f=static_cast<Decoder*>(data);f->demand=now_ns();
    if(!f->online||gs_get_color_space()!=GS_CS_SRGB){f->drawn=0;return;}
    DecoderImage image;
    {std::unique_lock lock(f->image_mutex,std::try_to_lock);if(lock&&!f->image.rgba.empty())image=std::move(f->image);}
    if(!image.rgba.empty()&&image.generation==f->generation&&image.presentation==f->presentation){
        if(!f->texture||gs_texture_get_width(f->texture)!=image.w||gs_texture_get_height(f->texture)!=image.h){
            if(f->texture)gs_texture_destroy(f->texture);
            f->texture=gs_texture_create(image.w,image.h,GS_RGBA,1,nullptr,GS_DYNAMIC);
        }
        if(f->texture){gs_texture_set_image(f->texture,image.rgba.data(),image.w*4,false);f->shown_generation=image.generation;f->shown_presentation=image.presentation;f->shown_at=image.completed_ns;f->shown_sequence=image.seq;f->shown_preview=image.view;}
    }
    if(!f->texture||f->shown_generation!=f->generation||f->shown_presentation!=f->presentation||
       !f->online||f->shown_preview!=f->preview||now_ns()-f->shown_at>500000000){f->drawn=0;return;}
    f->shown_view=f->shown_preview&7;
    f->drawn=f->shown_sequence;
    auto*effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
    if(effect){gs_effect_set_texture(gs_effect_get_param_by_name(effect,"image"),f->texture);
        while(gs_effect_loop(effect,"Draw"))gs_draw_sprite(f->texture,0,0,0);}
}
}
struct obs_source_info sight_mlvc_decoder_source_info={
    .id="lll.sight.mlvc_decoder_source",.type=OBS_SOURCE_TYPE_INPUT,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=[](void*){return "lll.sight Neural Video Decoder (Experimental)";},
    .create=decoder_create,.destroy=decoder_destroy,
    .get_width=[](void*p){return static_cast<Decoder*>(p)->w.load();},
    .get_height=[](void*p){return static_cast<Decoder*>(p)->h.load();},
    .get_defaults=defaults,.get_properties=decoder_properties,.update=decoder_update,.video_render=decoder_render,
};
