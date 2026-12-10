#pragma once
#include "revision_client.hpp"
#include "gpu_frame_v1.h"
namespace sight::interop {
// Bound on the existing graphics lane; never retain the borrowed texture.
class GpuFrameClient {
    CaptureSource owner_;
    synapse_gpu_frame_provider_v1 provider_{};
public:
    void reset(){owner_.reset();provider_={};}
    const CaptureSource &bound_source() const {return owner_;}
    bool bind(obs_source_t *target){
        if(!target){reset();return false;}
        if(matches_source(owner_,target))return provider_.visit;
        reset();owner_=capture_source(target);
        if(!owner_)return false;
        provider_.size=sizeof(provider_);provider_.abi=SYNAPSE_GPU_FRAME_ABI_V1;
        uint8_t storage[128];calldata_t args;
        calldata_init_fixed(&args,storage,sizeof(storage));
        calldata_set_ptr(&args,"provider",&provider_);
        if(!proc_handler_call(obs_source_get_proc_handler(target),SYNAPSE_GPU_FRAME_PROC_V1,&args)||
            provider_.size!=sizeof(provider_)||provider_.abi!=SYNAPSE_GPU_FRAME_ABI_V1)
            provider_={};
        return provider_.visit;
    }
    bool stage(obs_source_t *filter,obs_source_t *target,gs_stagesurf_t *surface,uint32_t w,uint32_t h){
        if(!provider_.visit||!owner_||!surface||!gs_get_context()||gs_get_effect()||
           gs_get_color_space()!=GS_CS_SRGB)return false;
        auto *held=obs_weak_source_get_source(owner_.get());
        if(!held)return false;
        struct Stage {gs_stagesurf_t *surface;uint32_t w,h;bool staged;};
        Stage state{surface,w,h,false};
        const bool direct=held==target&&obs_filter_get_parent(filter)==held&&
            obs_filter_get_target(filter)==held&&obs_source_get_type(held)==OBS_SOURCE_TYPE_INPUT&&
            obs_source_enabled(held)&&!obs_source_removed(held);
        int accepted=0;
        if(direct)accepted=provider_.visit(provider_.context,
            [](void *opaque,const synapse_gpu_frame_v1 *frame)->int{
                auto &s=*static_cast<Stage*>(opaque);
                if(s.staged||!frame||frame->size!=sizeof(*frame)||frame->abi!=SYNAPSE_GPU_FRAME_ABI_V1||
                   !frame->texture||!frame->sequence||!frame->published_ns||
                   frame->width!=s.w||frame->height!=s.h||
                   gs_texture_get_width(frame->texture)!=s.w||gs_texture_get_height(frame->texture)!=s.h||
                   gs_texture_get_color_format(frame->texture)!=GS_RGBA)return 0;
                gs_stage_texture(s.surface,frame->texture);s.staged=true;return 1;
            },&state);
        const bool ok=accepted==1&&state.staged&&obs_filter_get_target(filter)==held&&obs_filter_get_parent(filter)==held;
        obs_source_release(held);return ok;
    }
};
}
