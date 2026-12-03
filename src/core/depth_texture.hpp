#pragma once
#include <graphics/graphics.h>
#include "sight_depth_v1.h"
#include <cstdint>
#include <cstring>
#include <vector>

namespace lll {
enum class DepthTransfer { Failed, Uploaded, Reused };

// Graphics-context-owned cache for the visualization's exact R8 map.
// Explicit reset, like the other filter graphics resources, must run
// inside the OBS graphics context before destruction.
class DepthTexture {
    gs_texture_t *texture_=nullptr;
    uint32_t width_=0,height_=0;
    bool valid_=false;
    std::vector<uint8_t> uploaded_;
public:
    DepthTexture()=default;
    DepthTexture(const DepthTexture&)=delete;
    DepthTexture& operator=(const DepthTexture&)=delete;
    gs_texture_t *get() const {return valid_?texture_:nullptr;}
    void reset(){
        if(texture_)gs_texture_destroy(texture_);
        texture_=nullptr;width_=height_=0;valid_=false;
        std::vector<uint8_t>().swap(uploaded_);
    }
    DepthTransfer update(uint32_t w,uint32_t h,const std::vector<uint8_t>& pixels){
        if(!w||!h||w>SIGHT_DEPTH_MAX_EDGE||h>SIGHT_DEPTH_MAX_EDGE||
           pixels.size()!=size_t(w)*h){
            valid_=false;return DepthTransfer::Failed;
        }
        if(valid_&&texture_&&w==width_&&h==height_&&uploaded_==pixels)
            return DepthTransfer::Reused;
        valid_=false;
        if(texture_&&(w!=width_||h!=height_))reset();
        if(!texture_){
            texture_=gs_texture_create(w,h,GS_R8,1,nullptr,GS_DYNAMIC);
            width_=w;height_=h;
        }
        if(!texture_)return DepthTransfer::Failed;
        // Allocate before mapping; no allocation or inference mutex inside
        // the mapped-resource lifetime. Failed maps cannot certify old bytes.
        uploaded_.resize(pixels.size());
        uint8_t *mapped=nullptr;uint32_t pitch=0;
        if(!gs_texture_map(texture_,&mapped,&pitch))return DepthTransfer::Failed;
        bool ok=mapped&&pitch>=w;
        if(ok)for(uint32_t y=0;y<h;++y)
            std::memcpy(mapped+size_t(y)*pitch,pixels.data()+size_t(y)*w,w);
        gs_texture_unmap(texture_);
        if(!ok)return DepthTransfer::Failed;
        std::memcpy(uploaded_.data(),pixels.data(),pixels.size());
        valid_=true;return DepthTransfer::Uploaded;
    }
};
}
