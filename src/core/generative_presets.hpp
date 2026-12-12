#pragma once
#include <obs-module.h>
#include <string_view>

namespace sight::generative {
inline void tip(obs_properties_t* p,const char* key,const char* description){
    if(auto* prop=obs_properties_get(p,key))obs_property_set_long_description(prop,description);
}
struct LookPreset {const char* id;const char* name;const char* text;};
inline constexpr LookPreset looks[]={
    {"anime","Modern anime","clean modern anime illustration, expressive linework, soft cel shading, delicate colors"},
    {"pixel","16-bit pixel art","16-bit pixel art, carefully placed pixels, limited color palette, crisp edges"},
    {"watercolor","Watercolor","loose watercolor illustration, translucent washes, delicate pencil marks, textured paper"},
    {"ink","Ink illustration","expressive black ink illustration, fine cross-hatching, dramatic shadows, paper texture"},
    {"film","Retro film","vintage color film photography, gentle film grain, muted colors, soft highlight rolloff"},
    {"neon","Neon future","retro futuristic illustration, luminous neon highlights, deep blue shadows, geometric details"},
    {"clay","Clay miniature","handmade clay miniature, tactile surfaces, soft studio lighting, miniature set"},
    {"cinema","Cinematic lighting","cinematic illustration, natural lighting, detailed materials, balanced color and contrast"},
};
inline bool apply_look(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const std::string_view id=obs_data_get_string(d,"look_preset");
    if(id.empty())return false;
    for(const auto& p:looks)if(id==p.id){obs_data_set_string(d,"prompt",p.text);break;}
    obs_data_set_string(d,"look_preset","");return true;
}
struct LivePreset {const char* id;const char* name;int edge,steps,fps,sync,budget;double denoise,cfg,history;bool continuous;};
inline constexpr LivePreset live_presets[]={
    {"compact","Compact GPU · 256px / 3 GiB budget",256,1,3,1,3072,.35,1.,.15,true},
    {"gentle","Gentle live stylization",256,1,3,1,0,.20,1.,.25,true},
    {"balanced","Balanced live stylization",320,2,3,1,0,.35,1.,.15,true},
    {"detail","Detailed frame-locked",512,4,1,0,0,.40,1.2,0.,false},
    {"strong","Strong restyle · frame-locked",384,4,2,0,0,.65,1.5,0.,false},
    {"default","Restore original tuning",256,4,0,0,0,.35,1.2,0.,false},
};
inline bool apply_live(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const std::string_view id=obs_data_get_string(d,"performance_preset");
    if(id.empty())return false;
    for(const auto& p:live_presets)if(id==p.id){
        // Do not silently switch devices or select a model. Only offer the
        // compact memory budget when a GPU and tiny decoder are selected.
        const bool compact_ok=std::string_view(obs_data_get_string(d,"backend"))=="CUDA0"&&*obs_data_get_string(d,"taesd_path");
        obs_data_set_int(d,"long_edge",p.edge);obs_data_set_int(d,"steps",p.steps);
        obs_data_set_int(d,"max_generation_fps",p.fps);obs_data_set_int(d,"sync_mode",p.sync);
        obs_data_set_int(d,"vram_limit_mb",compact_ok?p.budget:0);
        obs_data_set_double(d,"denoise",p.denoise);obs_data_set_double(d,"cfg",p.cfg);
        obs_data_set_double(d,"temporal_stability",p.history);obs_data_set_bool(d,"continuous_denoise",p.continuous);
        break;
    }
    obs_data_set_string(d,"performance_preset","");return true;
}
struct MotionPreset{const char* id;const char* name;double zoom,x,y,rotation,denoise;};
inline constexpr MotionPreset motions[]={
    {"still","Steady evolving image",1.,0.,0.,0.,.20},
    {"push","Slow push in",1.008,0.,0.,0.,.25},
    {"pull","Slow pull out",.992,0.,0.,0.,.25},
    {"drift","Horizontal drift",1.002,2.,0.,0.,.25},
    {"rise","Floating upward",1.002,0.,-2.,0.,.25},
    {"orbit","Gentle orbit",1.004,0.,0.,.5,.30},
    {"dream","Dreamlike evolution",1.01,0.,0.,.25,.55},
    {"reset","Reset camera motion",1.,0.,0.,0.,.35},
};
inline bool apply_motion(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const std::string_view id=obs_data_get_string(d,"motion_preset");
    if(id.empty())return false;
    for(const auto& p:motions)if(id==p.id){
        obs_data_set_double(d,"zoom_factor",p.zoom);obs_data_set_double(d,"pan_x",p.x);
        obs_data_set_double(d,"pan_y",p.y);obs_data_set_double(d,"rotation_deg",p.rotation);
        obs_data_set_double(d,"denoising_strength",p.denoise);break;
    }
    obs_data_set_string(d,"motion_preset","");return true;
}
template<class T,size_t N>inline void add_presets(obs_properties_t* p,const char* key,const char* label,const T(&entries)[N],obs_property_modified_t apply,const char* description){
    auto* list=obs_properties_add_list(p,key,label,OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_STRING);
    obs_property_list_add_string(list,"Choose a preset…","");
    for(const auto& e:entries)obs_property_list_add_string(list,e.name,e.id);
    obs_property_set_modified_callback(list,apply);obs_property_set_long_description(list,description);
}
}
