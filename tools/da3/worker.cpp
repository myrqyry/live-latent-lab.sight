#include "core/da3_protocol.hpp"
#include "engine.hpp"
#include "compute_mode.hpp"
#include <unistd.h>
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <vector>
using namespace lll::da3;
static bool transfer(int fd,void* p,size_t n,bool write){
    auto* b=static_cast<unsigned char*>(p);
    while(n){
        const ssize_t k=write ? ::write(fd,b,n) : ::read(fd,b,n);
        if(k<0&&errno==EINTR)continue;
        if(k<=0)return false;
        b+=k;n-=size_t(k);
    }
    return true;
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    // Preserve socket response FD separately; upstream stdout logs must not
    // corrupt framing. Device override is confined to this child process.
    const int response=dup(STDOUT_FILENO);
    if(response<0||dup2(STDERR_FILENO,STDOUT_FILENO)<0)return 2;
    Header hdr{};
    if(!transfer(STDIN_FILENO,hdr.data(),sizeof(hdr),false)||
       hdr!=Header{magic,version,0,0})return 2;
    std::error_code ec;
    const auto bytes=std::filesystem::file_size(argv[1],ec);
    if(ec||!bytes||bytes>256u*1024u*1024u)return 3;
    if(setenv("DA_DEVICE","CUDA0",1))return 3;
    size_t free_bytes=0,total_bytes=0;
    if(cudaSetDevice(0)!=cudaSuccess||cudaMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess||
       free_bytes<2500ull*1024*1024){
        std::fprintf(stderr,"DA3 requires at least 2500 MiB available CUDA VRAM\n");return 3;
    }
    auto engine=da::Engine::load(argv[1],4);
    if(!engine||!da::gpu_mode()||engine->config().checkpoint_name!="DA3-SMALL"||
       engine->config().arch!="depthanything3"||engine->config().patch_size!=14||
       engine->config().embed_dim!=384||engine->is_mono()||engine->is_da2())return 3;
    std::fprintf(stderr,"SIGHT_DA3_CUDA_WORKER_20261210 DA3-SMALL GPU selected\n");
    if(!transfer(response,hdr.data(),sizeof(hdr),true))return 4;
    da::Image frame;
    std::vector<float> depth,confidence;
    std::vector<uint8_t> mask;
    while(transfer(STDIN_FILENO,hdr.data(),sizeof(hdr),false)){
        if(hdr[0]!=magic||hdr[1]!=version||!dimensions(hdr[2],hdr[3]))return 5;
        frame.w=int(hdr[2]);frame.h=int(hdr[3]);
        const auto n=pixels(hdr[2],hdr[3]);
        frame.rgb.resize(n*3);
        if(!transfer(STDIN_FILENO,frame.rgb.data(),frame.rgb.size(),false))return 5;
        int h=0,w=0;
        if(!engine->depth_image(frame,depth,confidence,h,w)||w!=frame.w||h!=frame.h||
           depth.size()!=n||confidence.size()!=n)return 6;
        if(!std::all_of(depth.begin(),depth.end(),[](float d){return std::isfinite(d)&&d>0;})||
           !std::all_of(confidence.begin(),confidence.end(),[](float d){return std::isfinite(d);}))return 6;
        const auto [mn,mx]=std::minmax_element(depth.begin(),depth.end());
        const float span=*mx-*mn;
        mask.resize(n);
        // DA3 raw depth is far-positive; Sight's existing map is near-white.
        for(size_t i=0;i<n;++i)mask[i]=span>1e-6f?
            uint8_t(std::lround(std::clamp((*mx-depth[i])/span,0.f,1.f)*255.f)):0;
        if(!transfer(response,hdr.data(),sizeof(hdr),true)||
           !transfer(response,mask.data(),mask.size(),true))return 7;
    }
    close(response);
}
