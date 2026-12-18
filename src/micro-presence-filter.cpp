#include <obs-module.h>
#include <graphics/graphics.h>
#include <callback/proc.h>
#include <atomic>
#include <memory>
#include <chrono>
#include "core/micro_presence_worker.hpp"
#include "core/analysis_capture.hpp"
namespace {
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
struct Filter {
    obs_source_t* context=nullptr;
    sight::micro::PresenceWorker worker;
    std::atomic<uint64_t> generation{1}, sequence{0}, minimum_sequence{1};
    std::atomic<uint64_t> submitted_generation{0};
    std::atomic<obs_source_t*> submitted_target{nullptr};
    std::atomic<uint64_t> submitted_dimensions{0};
    gs_texrender_t* capture=nullptr;
    gs_stagesurf_t* stage=nullptr;
    obs_source_t* target=nullptr; // Render-thread identity only, never dereferenced after capture.
    unsigned w=0,h=0;
    uint64_t staged_generation=0,stage_sequence=0;
    bool staged=false;
    Clock::time_point captured{},next{};
};
void reset(Filter* f){
    f->generation.fetch_add(1);
    f->submitted_generation.store(0);
}
void enabled(void* p,calldata_t*){reset(static_cast<Filter*>(p));}
void removed(void* p,obs_source_t*){reset(static_cast<Filter*>(p));}
void hidden(void* p){reset(static_cast<Filter*>(p));}
void read(void* p,calldata_t* c){
    auto* f=static_cast<Filter*>(p);
    calldata_set_bool(c,"available",false);
    calldata_set_int(c,"person_raw",0);calldata_set_int(c,"no_person_raw",0);
    calldata_set_int(c,"sequence",0);calldata_set_int(c,"capture_ms",0);
    const auto age=calldata_int(c,"max_age_ms");
    const auto generation=f->generation.load();
    auto* parent=obs_filter_get_parent(f->context);
    auto* target=obs_filter_get_target(f->context);
    if(age<1||age>500||!obs_source_enabled(f->context)||obs_source_removed(f->context)||
       !parent||!obs_source_enabled(parent)||obs_source_removed(parent)||!target||
       target!=f->submitted_target.load()||
       ((uint64_t(obs_source_get_base_width(target))<<32)|obs_source_get_base_height(target))!=f->submitted_dimensions.load()||
       f->submitted_generation.load()!=generation)return;
    auto r=f->worker.latest(std::chrono::milliseconds(age));
    if(!r||r->sequence<f->minimum_sequence.load()||f->generation.load()!=generation)return;
    calldata_set_int(c,"person_raw",r->scores.person_raw);
    calldata_set_int(c,"no_person_raw",r->scores.no_person_raw);
    calldata_set_int(c,"sequence",r->sequence);
    calldata_set_int(c,"capture_ms",std::chrono::duration_cast<std::chrono::milliseconds>(r->captured.time_since_epoch()).count());
    calldata_set_bool(c,"available",true);
}
const char* name(void*){return "lll.sight Micro Person Presence (experimental)";}
obs_properties_t* properties(void*){
    auto* p=obs_properties_create();
    obs_properties_add_text(p,"note","Local CPU person-presence classifier. Original video passes through. Center crop, 96×96 grayscale, up to 10 Hz. Not a bounding box, mask or identity detector. Read-only sight_micro_presence_read_v1.",OBS_TEXT_INFO);
    return p;
}
void* create(obs_data_t*,obs_source_t* context){
    try{
        auto f=std::make_unique<Filter>();f->context=context;
        if(!f->worker.start())return nullptr;
        proc_handler_add(obs_source_get_proc_handler(context),"void sight_micro_presence_read_v1(in int max_age_ms, out bool available, out int person_raw, out int no_person_raw, out int sequence, out int capture_ms)",read,f.get());
        signal_handler_connect(obs_source_get_signal_handler(context),"enable",enabled,f.get());
        return f.release();
    }catch(...){return nullptr;}
}
void destroy(void* p){
    auto* f=static_cast<Filter*>(p);
    signal_handler_disconnect(obs_source_get_signal_handler(f->context),"enable",enabled,f);
    f->worker.stop();
    obs_enter_graphics();
    if(f->stage)gs_stagesurface_destroy(f->stage);
    if(f->capture)gs_texrender_destroy(f->capture);
    obs_leave_graphics();delete f;
}
void render(void* p,gs_effect_t*){
    auto* f=static_cast<Filter*>(p);
    auto* target=obs_filter_get_target(f->context);
    unsigned w=target?obs_source_get_base_width(target):0,h=target?obs_source_get_base_height(target):0;
    if(target!=f->target||w!=f->w||h!=f->h){
        reset(f);f->target=target;f->w=w;f->h=h;f->staged=false;
    }
    if(!w||!h||!obs_source_enabled(f->context)){
        obs_source_skip_video_filter(f->context);return;
    }
    const auto generation=f->generation.load();
    const auto now=Clock::now();
    if(f->staged){
        if(f->staged_generation==generation){
            uint8_t* bytes=nullptr;uint32_t pitch=0;
            if(gs_stagesurface_map(f->stage,&bytes,&pitch)){
                if(f->worker.submit(bytes,size_t(pitch)*96,96,96,pitch,f->stage_sequence,f->captured)){
                    if(f->submitted_generation.load()!=generation)
                        f->minimum_sequence.store(f->stage_sequence);
                    f->submitted_target.store(target);
                    f->submitted_dimensions.store((uint64_t(w)<<32)|h);
                    f->submitted_generation.store(generation);
                }
                gs_stagesurface_unmap(f->stage);
            }
        }
        f->staged=false;
    }
    if(now>=f->next){
        f->next=now+100ms;
        if(!f->capture)f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
        if(!f->stage)f->stage=gs_stagesurface_create(96,96,GS_RGBA);
        if(f->capture&&f->stage){
            gs_texrender_reset(f->capture);
            if(gs_texrender_begin(f->capture,96,96)){
                gs_projection_push();gs_matrix_push();gs_matrix_identity();
                const unsigned side=std::min(w,h),left=(w-side)/2,top=(h-side)/2;
                gs_ortho(float(left),float(left+side),float(top),float(top+side),-100,100);
                vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
                gs_blend_state_push();gs_blend_function(GS_BLEND_ONE,GS_BLEND_ZERO);
                sight_draw_analysis_source(target);
                gs_blend_state_pop();gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->capture);
                if(auto* tex=gs_texrender_get_texture(f->capture)){
                    gs_stage_texture(f->stage,tex);
                    f->captured=now;f->stage_sequence=++f->sequence;f->staged_generation=generation;f->staged=true;
                }
            }
        }
    }
    obs_source_skip_video_filter(f->context);
}
}
obs_source_info sight_micro_presence_filter_info={
    .id="lll.sight.micro_presence_filter",.type=OBS_SOURCE_TYPE_FILTER,.output_flags=OBS_SOURCE_VIDEO,
    .get_name=name,.create=create,.destroy=destroy,.get_properties=properties,.hide=hidden,.video_render=render,.filter_remove=removed
};
