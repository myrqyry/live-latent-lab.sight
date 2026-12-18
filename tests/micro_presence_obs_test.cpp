#include <obs-module.h>
#include <graphics/graphics.h>
#include <callback/proc.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include "tensorflow/lite/micro/examples/person_detection/testdata/person_image_data.h"
#include "tensorflow/lite/micro/examples/person_detection/testdata/no_person_image_data.h"
using namespace std::chrono_literals;
namespace {
std::atomic<bool> person{true};
struct Source {gs_texture_t* images[2]{};};
const char* name(void*){return "Presence test";}
uint32_t width(void*){return 192;}
uint32_t height(void*){return 192;}
void* create(obs_data_t*,obs_source_t*){
    auto* s=new Source;
    obs_enter_graphics();
    for(int i=0;i<2;++i){
        const auto* input=i?g_person_image_data:g_no_person_image_data;
        std::array<uint8_t,192*192*4> rgba{};
        for(unsigned y=0;y<192;++y)for(unsigned x=0;x<192;++x){
            auto v=uint8_t(input[(y/2)*96+x/2]^128);
            auto* p=&rgba[(y*192+x)*4];p[0]=p[1]=p[2]=v;p[3]=255;
        }
        const uint8_t* p=rgba.data();s->images[i]=gs_texture_create(192,192,GS_RGBA,1,&p,0);
    }
    obs_leave_graphics();return s;
}
void destroy(void* p){auto* s=static_cast<Source*>(p);obs_enter_graphics();for(auto* t:s->images)if(t)gs_texture_destroy(t);obs_leave_graphics();delete s;}
void render(void* p,gs_effect_t*){auto* s=static_cast<Source*>(p);obs_source_draw(s->images[person?1:0],0,0,192,192,false);}
bool pixels(obs_source_t* src,std::array<uint8_t,192*192*4>& out){
    bool ok=false;
    obs_enter_graphics();
    auto* tex=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    auto* stage=gs_stagesurface_create(192,192,GS_RGBA);
    if(tex&&stage&&gs_texrender_begin(tex,192,192)){
        gs_projection_push();gs_matrix_push();gs_matrix_identity();
        gs_ortho(0,192,0,192,-100,100);
        vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
        obs_source_video_render(src);
        gs_matrix_pop();gs_projection_pop();gs_texrender_end(tex);
        if(auto* t=gs_texrender_get_texture(tex)){
            gs_stage_texture(stage,t);uint8_t* data=nullptr;uint32_t pitch=0;
            if(gs_stagesurface_map(stage,&data,&pitch)){
                if(pitch>=768){for(unsigned y=0;y<192;++y)std::memcpy(out.data()+y*768,data+y*pitch,768);ok=true;}
                gs_stagesurface_unmap(stage);
            }
        }
    }
    if(stage)gs_stagesurface_destroy(stage);if(tex)gs_texrender_destroy(tex);
    obs_leave_graphics();return ok;
}
struct Result{bool available=false;long long score=0,seq=0;};
Result read(obs_source_t* f){calldata_t c{};calldata_set_int(&c,"max_age_ms",500);Result r;
 if(proc_handler_call(obs_source_get_proc_handler(f),"sight_micro_presence_read_v1",&c)){
 r.available=calldata_bool(&c,"available");r.score=calldata_int(&c,"person_raw");r.seq=calldata_int(&c,"sequence");}
 calldata_free(&c);return r;}
}
int main(int argc,char** argv){
 if(argc!=3||!obs_startup("en-US",nullptr,nullptr))return 2;
 obs_video_info v{};v.graphics_module="libobs-opengl";v.fps_num=30;v.fps_den=1;v.base_width=v.output_width=192;v.base_height=v.output_height=192;v.output_format=VIDEO_FORMAT_RGBA;v.colorspace=VIDEO_CS_DEFAULT;v.range=VIDEO_RANGE_DEFAULT;v.scale_type=OBS_SCALE_DISABLE;
 if(obs_reset_video(&v)!=OBS_VIDEO_SUCCESS)return 3;
 obs_module_t* mod=nullptr;if(obs_open_module(&mod,argv[1],argv[2])!=MODULE_SUCCESS||!obs_init_module(mod))return 4;
 if(!obs_get_source_output_flags("lll.sight.micro_presence_filter")){puts("MICRO_PRESENCE_REGISTRATION_MISSING");return 5;}
 obs_source_info info{};info.id="micro_presence_fixture";info.type=OBS_SOURCE_TYPE_INPUT;info.output_flags=OBS_SOURCE_VIDEO;info.get_name=name;info.create=create;info.destroy=destroy;info.get_width=width;info.get_height=height;info.video_render=render;obs_register_source(&info);
 auto* src=obs_source_create(info.id,"fixture",nullptr,nullptr);auto* f=obs_source_create("lll.sight.micro_presence_filter","presence",nullptr,nullptr);if(!src||!f)return 6;
 std::array<uint8_t,192*192*4> before{},after{};
 bool baseline=pixels(src,before);
 obs_source_filter_add(src,f);obs_set_output_source(0,src);obs_source_inc_active(src);
 auto wait=[&](auto predicate){for(int i=0;i<120;++i){auto r=read(f);if(predicate(r))return r;std::this_thread::sleep_for(25ms);}return Result{};};
 auto yes=wait([](Result r){return r.available&&r.score>80;});
 bool dry=baseline&&pixels(src,after)&&before==after&&before[3]==255;
 person=false;
 auto no=wait([&](Result r){return r.available&&r.seq>yes.seq&&r.score<-20;});
 obs_source_set_enabled(f,false);bool disabled=!read(f).available;
 obs_source_set_enabled(f,true);bool reenabled=!read(f).available;
 person=true;
 auto again=wait([&](Result r){return r.available&&r.seq>no.seq&&r.score>80;});
 obs_set_output_source(0,nullptr);obs_source_dec_active(src);
 std::this_thread::sleep_for(750ms);bool expired=!read(f).available;
 obs_source_filter_remove(src,f);bool detached=!read(f).available;
 obs_source_release(f);obs_source_release(src);obs_wait_for_destroy_queue();obs_shutdown();
 bool ok=dry&&yes.available&&no.available&&disabled&&reenabled&&again.available&&expired&&detached;
 printf("MICRO_PRESENCE_OBS yes=%lld no=%lld again=%lld disabled=%d reset=%d expired=%d detached=%d pixel_exact=%d pass=%d\n",yes.score,no.score,again.score,disabled,reenabled,expired,detached,dry,ok);return ok?0:1;
}
