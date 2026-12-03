#include <obs.h>
#include "core/depth_texture.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <vector>
using lll::DepthTexture;
using lll::DepthTransfer;
static bool matches(gs_texture_t *tex,uint32_t w,uint32_t h,const std::vector<uint8_t>& bytes)
{
    if(!tex||gs_texture_get_width(tex)!=w||gs_texture_get_height(tex)!=h||
        gs_texture_get_color_format(tex)!=GS_R8)return false;
    auto *stage=gs_stagesurface_create(w,h,GS_R8);
    if(!stage)return false;
    gs_stage_texture(stage,tex);
    uint8_t *p=nullptr;uint32_t pitch=0;
    bool ok=false;
    if(gs_stagesurface_map(stage,&p,&pitch)){
        ok=pitch>=w;
        for(uint32_t y=0;ok&&y<h;++y)
            ok=std::memcmp(p+y*pitch,bytes.data()+y*w,w)==0;
        gs_stagesurface_unmap(stage);
    }
    gs_stagesurface_destroy(stage);return ok;
}
int main(){
    if(!obs_startup("en-US",nullptr,nullptr))return 2;
    obs_video_info v{};v.graphics_module="libobs-opengl";
    v.fps_num=30;v.fps_den=1;v.base_width=v.base_height=v.output_width=v.output_height=128;
    v.output_format=VIDEO_FORMAT_RGBA;v.scale_type=OBS_SCALE_DISABLE;
    if(obs_reset_video(&v)!=OBS_VIDEO_SUCCESS)return 3;
    obs_enter_graphics();
    DepthTexture map,other;
    std::vector<uint8_t> data(252*140);
    for(size_t i=0;i<data.size();++i)data[i]=uint8_t(i%251);
    bool ok=map.update(252,140,data)==DepthTransfer::Uploaded&&matches(map.get(),252,140,data);
    auto *original=map.get();
    for(int i=0;i<120;++i)ok&=map.update(252,140,data)==DepthTransfer::Reused;
    ok&=map.get()==original&&matches(map.get(),252,140,data);
    data.back()^=1;
    ok&=map.update(252,140,data)==DepthTransfer::Uploaded&&map.get()==original&&matches(map.get(),252,140,data);
    std::vector<uint8_t> flat(252*140,127);
    ok&=other.update(252,140,flat)==DepthTransfer::Uploaded&&matches(other.get(),252,140,flat)&&matches(map.get(),252,140,data);
    ok&=map.update(140,252,data)==DepthTransfer::Uploaded&&matches(map.get(),140,252,data);
    ok&=map.update(140,252,{})==DepthTransfer::Failed&&!map.get();
    ok&=map.update(140,252,data)==DepthTransfer::Uploaded&&matches(map.get(),140,252,data);
    map.reset();
    ok&=!map.get()&&map.update(140,252,data)==DepthTransfer::Uploaded&&matches(map.get(),140,252,data);
    map.reset();other.reset();
    obs_leave_graphics();obs_shutdown();
    printf("SIGHT_DEPTH_TEXTURE unchanged=120 changed=1 resize=1 retry=1 reset=1 independent=1 PASS=%d\n",int(ok));
    return ok?0:1;
}
