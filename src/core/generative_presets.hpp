#pragma once
#include <obs-module.h>
#include <string_view>

namespace sight::generative {
inline void tip(obs_properties_t* p,const char* key,const char* description){
    if(auto* prop=obs_properties_get(p,key))obs_property_set_long_description(prop,description);
}
struct PromptPreset{const char* mode;const char* id;const char* name;const char* text;};
inline constexpr PromptPreset prompts[]={
    {"text","cabin","Mountain cabin","a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration"},
    {"text","pixel","Pixel art landscape","A peaceful little seaside town at sunset, crisp 16-bit pixel art, limited pastel palette, detailed tiled rooftops."},
    {"text","anime","Anime background","A quiet sunlit neighborhood with plants and overhead power lines, hand-painted modern anime background, soft colors."},
    {"text","photo","Cinematic portrait","A cinematic portrait in a warmly lit studio, natural skin texture, shallow depth of field, soft directional light."},
    {"text","product","Product photograph","A small ceramic object on a simple pedestal, clean studio product photography, soft shadows, neutral background."},
    {"text","dream","Dreamlike illustration","An otherworldly garden of glowing flowers, dreamy pastel atmosphere, soft gradients and delicate illustration."},
    {"text","retro","Retro futuristic city","A retro futuristic city at blue hour, neon signage, geometric architecture, atmospheric film grain."},
    {"style","anime","Modern anime","Convert this image into a clean modern anime illustration, keep the same composition."},
    {"style","watercolor","Watercolor","Repaint this entire image as a loose watercolor painting on paper: soft washes, bleeding edges, visible paper texture, light pencil lines. Keep the same composition, people and objects in the same places."},
    {"style","pixel","Pixel art","Convert this image into a crisp 16-bit pixel art illustration with a limited color palette. Preserve the composition and recognizable subjects."},
    {"style","ink","Ink and paper","Redraw this image in expressive black ink with subtle paper grain and fine cross-hatching. Preserve the composition."},
    {"style","clay","Clay miniature","Reimagine this scene as a handmade clay miniature with soft studio lighting. Keep the same subjects and arrangement."},
    {"style","comic","Graphic novel","Render this scene as a graphic novel panel with bold outlines and restrained color. Preserve the composition."},
    {"style","retro","Retro film","Give this image the look of a vintage color film photograph with gentle grain and warm highlights. Preserve the scene."},
    {"hed","photo","Natural photograph","A natural photograph with realistic materials, balanced daylight, clear details and soft shadows."},
    {"hed","anime","Anime illustration","A clean modern anime illustration, expressive linework, flat colors and soft shading."},
    {"hed","ink","Illustrated ink","A carefully inked illustration with cross-hatched shadows and a restrained warm palette."},
    {"hed","product","Studio object","A polished studio product photograph, clean surfaces and diffuse lighting."},
    {"depth","photo","Natural environment","A natural photograph of the scene, realistic materials, soft daylight and atmospheric perspective."},
    {"depth","miniature","Miniature diorama","A detailed miniature diorama with handmade materials, soft studio lighting and subtle depth of field."},
    {"depth","anime","Anime scenery","A hand-painted anime background with gentle lighting, rich colors and clear foreground and background."},
    {"depth","cinema","Cinematic scene","A cinematic scene with dramatic but natural lighting, subtle haze and realistic surface detail."},
};
inline void fill_prompts(obs_property_t* list,std::string_view mode){
    obs_property_list_clear(list);
    obs_property_list_add_string(list,"Choose a prompt preset…","");
    for(const auto& p:prompts)if(mode==p.mode)obs_property_list_add_string(list,p.name,p.id);
}
inline bool apply_prompt(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const std::string_view id=obs_data_get_string(d,"prompt_preset"),mode=obs_data_get_string(d,"mode");
    if(id.empty())return false;
    for(const auto& p:prompts)if(mode==p.mode&&id==p.id){
        obs_data_set_string(d,"prompt",p.text);
        obs_data_set_string(d,"prompt_preset","");return true;
    }
    obs_data_set_string(d,"prompt_preset","");return true;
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
struct EffectPreset{const char* id;const char* name;int density,strength,angle;};
inline constexpr EffectPreset effects[]={
    {"mist","Light mist",12,60,0},{"fog","Dense fog",45,100,0},{"haze","Subtle distance haze",8,35,0},
    {"left","Soft light from left",20,55,-65},{"right","Soft light from right",20,55,65},{"front","Front light",20,75,0},
    {"default","Restore effect defaults",20,100,0},
};
inline bool apply_effect(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const std::string_view id=obs_data_get_string(d,"effect_preset");
    if(id.empty())return false;
    for(const auto& p:effects)if(id==p.id){
        obs_data_set_int(d,"density",p.density);obs_data_set_int(d,"strength",p.strength);obs_data_set_int(d,"angle",p.angle);break;
    }
    obs_data_set_string(d,"effect_preset","");return true;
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
