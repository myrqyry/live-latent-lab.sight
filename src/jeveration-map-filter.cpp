#include <obs-module.h>
#include <graphics/vec2.h>
#include <graphics/vec3.h>
#include "core/sight_still_map_v1.h"
#include "core/generative_presets.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>

namespace {
struct Filter {
    obs_source_t* source=nullptr;
    gs_effect_t* effect=nullptr;
    std::atomic<int> class_id{8},density{20},strength{100},angle{0};
};
const char* name(void*){return obs_module_text("Jeveration.MapFilter");}
void defaults(obs_data_t* s){
    obs_data_set_default_int(s,"class_id",8);
    obs_data_set_default_int(s,"density",20);
    obs_data_set_default_int(s,"strength",100);
    obs_data_set_default_int(s,"angle",0);
}
void update(void* data,obs_data_t* s){
    auto& f=*static_cast<Filter*>(data);
    f.class_id=int(std::clamp<int64_t>(obs_data_get_int(s,"class_id"),0,12));
    f.density=int(std::clamp<int64_t>(obs_data_get_int(s,"density"),0,100));
    f.strength=int(std::clamp<int64_t>(obs_data_get_int(s,"strength"),0,100));
    f.angle=int(std::clamp<int64_t>(obs_data_get_int(s,"angle"),-180,180));
}
void* create(obs_data_t* s,obs_source_t* source){
    auto* f=new Filter;f->source=source;update(f,s);
    obs_enter_graphics();
    if(auto* path=obs_module_file("sight-still-map.effect")){
        char* error=nullptr;f->effect=gs_effect_create_from_file(path,&error);
        if(error){blog(LOG_ERROR,"[Sight Still Map] %s",error);bfree(error);}bfree(path);
    }
    obs_leave_graphics();
    if(!f->effect){delete f;return nullptr;}
    return f;
}
void destroy(void* data){
    auto* f=static_cast<Filter*>(data);
    obs_enter_graphics();if(f->effect)gs_effect_destroy(f->effect);obs_leave_graphics();delete f;
}
obs_properties_t* properties(void*){
    auto* p=obs_properties_create();
    obs_properties_add_text(p,"info",obs_module_text("Jeveration.MapFilterInfo"),OBS_TEXT_INFO);
    sight::generative::add_presets(p,"effect_preset","Apply effect preset",sight::generative::effects,sight::generative::apply_effect,"Adjust fog density, light angle and strength. The last analyzed map determines the effect; class selection stays unchanged. No new inference.");
    auto* c=obs_properties_add_list(p,"class_id",obs_module_text("Jeveration.MapClass"),OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    const char* names[]={"Bed","Books","Ceiling","Chair","Floor","Furniture","Objects","Picture","Sofa","Table","TV","Wall","Window"};
    for(int i=0;i<13;i++)obs_property_list_add_int(c,names[i],i);
    obs_properties_add_int_slider(p,"density",obs_module_text("Jeveration.MapDensity"),0,100,1);
    obs_properties_add_int_slider(p,"strength",obs_module_text("Jeveration.MapStrength"),0,100,1);
    obs_properties_add_int_slider(p,"angle",obs_module_text("Jeveration.MapLightAngle"),-180,180,1);
    using sight::generative::tip;
    tip(p,"class_id","Keep only pixels belonging to the selected NYU13 indoor semantic class. Other pixels become transparent; does not detect people.");
    tip(p,"density","Fog attenuation per estimated meter. Higher values make distant surfaces hazier. Only used with depth maps.");
    tip(p,"strength","Blend fog or directional relighting. Zero restores the original analyzed photo; does not affect semantic isolation.");
    tip(p,"angle","Light azimuth in degrees; fixed elevation. Only used with surface normals. No additional inference.");
    return p;
}
void render(void* data,gs_effect_t*){
    auto& f=*static_cast<Filter*>(data);
    auto* target=obs_filter_get_target(f.source);
    // Only direct upstream Jeveration producer; never match arbitrary
    // still/live sources by dimensions or search by user-facing name.
    if(!target||target!=obs_filter_get_parent(f.source)||!obs_source_enabled(target)||
       obs_source_removed(target)||std::strcmp(obs_source_get_unversioned_id(target),"lll.sight.jeveration")){
        obs_source_skip_video_filter(f.source);return;
    }
    std::unique_ptr<obs_source_t,decltype(&obs_source_release)> hold(obs_source_get_ref(target),obs_source_release);
    if(!hold){obs_source_skip_video_filter(f.source);return;}
    sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
    calldata_t args;calldata_init(&args);calldata_set_ptr(&args,"view",&v);
    bool available=false;
    bool called=proc_handler_call(obs_source_get_proc_handler(target),SIGHT_STILL_MAP_PROC_V1,&args)&&calldata_get_bool(&args,"available",&available);
    calldata_free(&args);
    if(!called||!available||!v.photo||!v.map||!v.sequence||!v.width||!v.height||
       v.task<1||v.task>3||!f.effect){obs_source_skip_video_filter(f.source);return;}
    if(!obs_source_process_filter_begin(f.source,GS_RGBA,OBS_NO_DIRECT_RENDERING))return;
    auto* e=f.effect;
    gs_effect_set_texture(gs_effect_get_param_by_name(e,"photo_image"),static_cast<gs_texture_t*>(v.photo));
    gs_effect_set_texture(gs_effect_get_param_by_name(e,"map_image"),static_cast<gs_texture_t*>(v.map));
    const auto scale=std::max(v.width,v.height);
    const auto w=std::max(1u,(512*v.width+scale/2)/scale),h=std::max(1u,(512*v.height+scale/2)/scale);
    vec2 fit,offset;vec2_set(&fit,float(w)/512.f,float(h)/512.f);
    vec2_set(&offset,float((512-w)/2)/512.f,float((512-h)/2)/512.f);
    gs_effect_set_vec2(gs_effect_get_param_by_name(e,"fit_offset"),&offset);
    gs_effect_set_vec2(gs_effect_get_param_by_name(e,"fit"),&fit);
    gs_effect_set_int(gs_effect_get_param_by_name(e,"task"),int(v.task));
    gs_effect_set_int(gs_effect_get_param_by_name(e,"class_id"),f.class_id.load());
    gs_effect_set_float(gs_effect_get_param_by_name(e,"fog_density"),f.density.load()/100.f);
    gs_effect_set_float(gs_effect_get_param_by_name(e,"strength"),f.strength.load()/100.f);
    const float radians=f.angle.load()*3.14159265359f/180.f;
    vec3 light;vec3_set(&light,.70710678f*std::sin(radians),.70710678f*std::cos(radians),.70710678f);
    gs_effect_set_vec3(gs_effect_get_param_by_name(e,"light_direction"),&light);
    obs_source_process_filter_end(f.source,e,512,512);
}
}
obs_source_info jeveration_map_filter_info={
    .id="lll.sight.jeveration_map_filter",.type=OBS_SOURCE_TYPE_FILTER,
    .output_flags=OBS_SOURCE_VIDEO,.get_name=name,.create=create,.destroy=destroy,
    .get_defaults=defaults,.get_properties=properties,.update=update,.video_render=render,
};
