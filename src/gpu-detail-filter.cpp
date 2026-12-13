#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec2.h>
#include <algorithm>
#include <cmath>
#include <mutex>

namespace {
struct Settings {float strength=0.5f, noise=0.02f, limit=0.04f;};
struct Detail {
    obs_source_t *source;
    gs_effect_t *effect=nullptr;
    gs_eparam_t *step=nullptr,*strength=nullptr,*noise=nullptr,*limit=nullptr;
    std::mutex mutex;
    Settings settings;
    explicit Detail(obs_source_t *s):source(s){}
};
const char *name(void*) {return "lll.sight GPU Detail";}
float bounded(obs_data_t *s,const char *key,double fallback,double max){
    const auto value=obs_data_get_double(s,key);
    return float(std::clamp(std::isfinite(value)?value:fallback,0.,max));
}
void update(void *opaque,obs_data_t *s){
    auto *f=static_cast<Detail*>(opaque);
    const Settings cfg{bounded(s,"strength",.5,2.),bounded(s,"noise_floor",.02,1.),bounded(s,"halo_limit",.04,.25)};
    std::lock_guard lock(f->mutex);f->settings=cfg;
}
void *create(obs_data_t *s,obs_source_t *source){
    auto *f=new Detail(source);update(f,s);
    char *path=obs_module_file("sight-gpu-detail.effect");
    obs_enter_graphics();
    if(path){
        char *error=nullptr;f->effect=gs_effect_create_from_file(path,&error);
        if(error){blog(LOG_WARNING,"[Sight/GPU Detail] %s",error);bfree(error);}
        bfree(path);
    }
    if(f->effect){
        f->step=gs_effect_get_param_by_name(f->effect,"pixel_step");
        f->strength=gs_effect_get_param_by_name(f->effect,"strength");
        f->noise=gs_effect_get_param_by_name(f->effect,"noise_floor");
        f->limit=gs_effect_get_param_by_name(f->effect,"halo_limit");
        if(!f->step||!f->strength||!f->noise||!f->limit){
            gs_effect_destroy(f->effect);f->effect=nullptr;
        }
    }
    obs_leave_graphics();
    if(!f->effect)blog(LOG_WARNING,"[Sight/GPU Detail] Shader unavailable; bypassing");
    return f;
}
void destroy(void *opaque){
    auto *f=static_cast<Detail*>(opaque);
    obs_enter_graphics();if(f->effect)gs_effect_destroy(f->effect);obs_leave_graphics();delete f;
}
void defaults(obs_data_t *s){
    obs_data_set_default_double(s,"strength",.5);
    obs_data_set_default_double(s,"noise_floor",.02);
    obs_data_set_default_double(s,"halo_limit",.04);
}
obs_properties_t *properties(void*){
    auto *p=obs_properties_create();
    obs_properties_add_float_slider(p,"strength","Detail strength",0,2,.01);
    auto *noise=obs_properties_add_float_slider(p,"noise_floor","Noise suppression",0,1,.005);
    obs_property_set_long_description(noise,"Suppress small luminance changes before sharpening.");
    auto *limit=obs_properties_add_float_slider(p,"halo_limit","Maximum correction",0,.25,.005);
    obs_property_set_long_description(limit,"Bounds the luminance correction per pixel. Zero is bypass.");
    return p;
}
void render(void *opaque,gs_effect_t*){
    auto *f=static_cast<Detail*>(opaque);Settings cfg;
    {std::lock_guard lock(f->mutex);cfg=f->settings;}
    auto *target=obs_filter_get_target(f->source);
    const gs_color_space preferred[]={GS_CS_SRGB,GS_CS_SRGB_16F,GS_CS_709_EXTENDED,GS_CS_709_SCRGB};
    if(!f->effect||!target||cfg.strength<=0||cfg.limit<=0||cfg.noise>=1||
        gs_get_color_space()!=GS_CS_SRGB||obs_source_get_color_space(target,4,preferred)!=GS_CS_SRGB){
        obs_source_skip_video_filter(f->source);return;
    }
    const auto w=obs_source_get_base_width(target),h=obs_source_get_base_height(target);
    if(!w||!h){obs_source_skip_video_filter(f->source);return;}
    if(!obs_source_process_filter_begin_with_color_space(f->source,GS_RGBA,GS_CS_SRGB,OBS_NO_DIRECT_RENDERING))return;
    vec2 step;vec2_set(&step,1.f/w,1.f/h);
    gs_effect_set_vec2(f->step,&step);gs_effect_set_float(f->strength,cfg.strength);
    gs_effect_set_float(f->noise,cfg.noise);gs_effect_set_float(f->limit,cfg.limit);
    obs_source_process_filter_end(f->source,f->effect,w,h);
}
}
obs_source_info sight_gpu_detail_filter_info={
    .id="lll.sight.gpu_detail_filter",.type=OBS_SOURCE_TYPE_FILTER,.output_flags=OBS_SOURCE_VIDEO,
    .get_name=name,.create=create,.destroy=destroy,.get_defaults=defaults,.get_properties=properties,
    .update=update,.video_render=render,
};
