#pragma once
#include <obs-module.h>
#include <atomic>
#include <array>
#include "sight_gpu_map_v2.h"
#include <cstdint>
#include <vector>
#include "depth_temporal_policy.hpp"

namespace lll {
struct SharedGpuMap {
    // Separate from visualization: only a consumer request may allocate or
    // update the shared texture. Rendering upstream cannot mutate a lease.
    gs_texture_t *shared_texture=nullptr;
    std::vector<uint8_t> shared_upload;
    uint64_t shared_sequence=0,shared_generation=0,shared_capture_ms=0,shared_policy=0;
    uint32_t shared_source_width=0,shared_source_height=0;
    // Render requests demand; tick services each observed request at most once.
    std::atomic<uint64_t> shared_requested_ms{0},shared_request{0};
    uint64_t shared_serviced=0;
    std::atomic<uint64_t> shared_candidate{0},shared_prepared{0};
    bool shared_pinned=false,shared_exclusive=false;
    std::array<uint64_t,SIGHT_GPU_MAP_MAX_READERS> reader_tokens{};
    uint64_t next_reader_token=0;
    std::atomic<int64_t> shared_uploads{0},shared_leases{0},shared_active{0},shared_bytes{0};
    // Called with graphics ownership. Model worker never touches the texture.
    void release_texture() {
        if(shared_pinned)return;
        if(shared_texture)gs_texture_destroy(shared_texture);
        shared_texture=nullptr;shared_sequence=0;shared_bytes=0;shared_prepared=0;
        std::vector<uint8_t>().swap(shared_upload);
    }
    bool upload(uint32_t w,uint32_t h,uint64_t seq) {
        if(shared_pinned||!w||!h||!seq)return false;
        if(shared_texture&&shared_sequence==seq)return true;
        if(shared_upload.size()!=size_t(w)*h)return false;
        if(shared_texture&&(gs_texture_get_width(shared_texture)!=w||
                            gs_texture_get_height(shared_texture)!=h)){
            gs_texture_destroy(shared_texture);shared_texture=nullptr;
            shared_sequence=0;shared_bytes=0;shared_prepared=0;
        }
        if(!shared_texture)shared_texture=gs_texture_create(w,h,GS_R8,1,nullptr,GS_DYNAMIC);
        if(!shared_texture)return false;
        gs_texture_set_image(shared_texture,shared_upload.data(),w,false);
        shared_sequence=seq;shared_bytes=int64_t(w)*h;++shared_uploads;
        return true;
    }
    template<class Wanted,class Prepare>
    void tick(Wanted wanted,Prepare prepare) {
        const auto request=shared_request.load();
        const auto candidate=shared_candidate.load();
        if(!wanted()){
            if(!shared_bytes.load())return;
        }else if(request==shared_serviced)return;
        else if((!candidate&&!shared_bytes.load())||
            (candidate&&candidate==shared_prepared.load()&&shared_bytes.load())){
            shared_serviced=request;return;
        }
        obs_enter_graphics();
        if(!shared_pinned){
            if(!wanted())release_texture();
            else prepare();
            shared_serviced=request;
        }
        obs_leave_graphics();
    }
    void request(uint64_t now) {
        shared_requested_ms=now;++shared_request;
    }
    bool available(uint64_t now,uint32_t age,uint64_t generation,uint64_t policy,
                   uint32_t sw,uint32_t sh,bool model_ready) const {
        return shared_texture&&shared_candidate.load()&&shared_prepared.load()&&
               shared_generation==generation&&model_ready&&shared_policy==policy&&
               sw==shared_source_width&&sh==shared_source_height&&
               depth_result_recent(now,shared_capture_ms,age);
    }
    template<class View>
    void fill(View &view) {
        view.width=gs_texture_get_width(shared_texture);view.height=gs_texture_get_height(shared_texture);
        view.source_width=shared_source_width;view.source_height=shared_source_height;
        view.sequence=shared_sequence;view.texture=shared_texture;
    }
    template<class View>
    bool acquire(uint64_t now,uint32_t age,uint64_t generation,uint64_t policy,
                 uint32_t sw,uint32_t sh,bool model_ready,View &view) {
        if(shared_pinned||!available(now,age,generation,policy,sw,sh,model_ready))return false;
        shared_pinned=shared_exclusive=true;shared_active=1;++shared_leases;
        fill(view);
        return true;
    }
    void release() {
        if(!shared_exclusive)return;
        shared_exclusive=shared_pinned=false;shared_active=0;
    }
    bool acquire_shared(uint64_t now,uint32_t age,uint64_t generation,uint64_t policy,
                        uint32_t sw,uint32_t sh,bool model_ready,sight_gpu_map_view_v2 &view) {
        if(shared_exclusive||!available(now,age,generation,policy,sw,sh,model_ready)||
           next_reader_token==UINT64_MAX)return false;
        for(auto &slot:reader_tokens)if(!slot){
            slot=++next_reader_token;
            shared_pinned=true;++shared_active;++shared_leases;
            fill(view);view.token=slot;return true;
        }
        return false;
    }
    void release_shared(uint64_t token) {
        if(!token||shared_exclusive)return;
        for(auto &slot:reader_tokens)if(slot==token){
            slot=0;
            shared_pinned=(--shared_active)!=0;
            return;
        }
    }
};
} // namespace lll
