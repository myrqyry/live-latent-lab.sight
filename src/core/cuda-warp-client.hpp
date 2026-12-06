#pragma once
#include "cuda-warp-abi.h"
#include "flow-matte.hpp"
#include <dlfcn.h>
#include <string>
namespace sight {
// Worker-confined optional Linux backend; no CUDA headers or link dependency.
class CudaWarpClient {
    std::string path_;
    void* lib_=nullptr;
    const sight_cuda_warp_api_v1* api_=nullptr;
    void* context_=nullptr;
    using GraphStats=void(*)(void*,uint64_t*,uint64_t*);
    GraphStats graph_stats_=nullptr;
    uint64_t retired_replays_=0;
    uint64_t current_replays()const noexcept{
        uint64_t n=0;
        if(context_&&graph_stats_)graph_stats_(context_,nullptr,&n);
        return n;
    }
    bool disabled_=false;
    void close() noexcept {
        release();
        api_=nullptr;graph_stats_=nullptr;
        if(lib_)dlclose(lib_);
        lib_=nullptr;
    }
    bool load() noexcept {
        if(api_)return true;
        lib_=dlopen(path_.c_str(),RTLD_NOW|RTLD_LOCAL);
        if(!lib_)return false;
        auto get=reinterpret_cast<sight_cuda_warp_get_api_v1_fn>(
            dlsym(lib_,"sight_cuda_warp_get_api_v1"));
        api_=get?get():nullptr;
        if(!api_||api_->version!=1||api_->struct_size!=sizeof(sight_cuda_warp_api_v1)||
           !api_->create||!api_->destroy||!api_->apply){close();return false;}
        graph_stats_=reinterpret_cast<GraphStats>(dlsym(lib_,"sight_cuda_warp_graph_stats_v1"));
        return true;
    }
public:
    CudaWarpClient()=default;
    ~CudaWarpClient(){close();}
    CudaWarpClient(const CudaWarpClient&)=delete;
    CudaWarpClient& operator=(const CudaWarpClient&)=delete;
    uint64_t graph_replays()const noexcept{return retired_replays_+current_replays();}
    bool disabled()const noexcept{return disabled_;}
    bool requested()const noexcept{return !path_.empty();}
    void release()noexcept{
        if(context_){retired_replays_+=current_replays();api_->destroy(context_);}
        context_=nullptr;
    }
    void configure(std::string path){
        close();path_=std::move(path);disabled_=false;retired_replays_=0;
    }
    // Resolve beside the calling module, never from cwd or a search-path name.
    static std::string sibling_library(){
        static const char anchor=0;
        Dl_info info{};
        if(!dladdr(&anchor,&info)||!info.dli_fname)return {};
        std::string path(info.dli_fname);
        const auto slash=path.find_last_of('/');
        if(slash==std::string::npos||path.front()!='/')return {};
        return path.substr(0,slash+1)+"libsight-longpipe-cuda-warp.so";
    }
    bool try_apply(std::vector<uint8_t>& alpha,const std::vector<uint8_t>& rgb,
        const std::vector<uint8_t>& prev,const std::vector<uint8_t>& prgb,
        unsigned w,unsigned h,const std::vector<float>& flow,unsigned fw,unsigned fh,
        unsigned bw,unsigned bh,float retention,size_t& changed)noexcept{
        // Read-only RGB inputs may be identical; only alpha is published.
        const size_t n=size_t(w)*h,fn=size_t(fw)*fh;
        if(disabled_||path_.empty()||!w||!h||!fw||!fh||!bw||!bh||
           w>1280||h>1280||fw>320||fh>320||!(retention>0)||&alpha==&prev||
           alpha.size()!=n||prev.size()!=n||rgb.size()!=3*n||prgb.size()!=3*n||
           flow.size()!=2*fn)return false;
        if(!load()){disabled_=true;return false;}
        if(!context_)context_=api_->create();
        if(!context_){disabled_=true;return false;}
        const sight_cuda_warp_frame_v1 f{alpha.data(),rgb.data(),prev.data(),prgb.data(),
            flow.data(),alpha.size(),rgb.size(),prev.size(),prgb.size(),flow.size(),
            w,h,fw,fh,bw,bh,retention};
        const int rc=api_->apply(context_,&f,&changed);
        if(rc==1)return true;
        if(rc<0){release();disabled_=true;}
        return false;
    }
};
}
