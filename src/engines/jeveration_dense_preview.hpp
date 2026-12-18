#pragma once
#include "jeveration_native.hpp"
#include <array>
#include <optional>
#include <string_view>
namespace lll::engines::jeveration {
inline std::optional<DenseTask> dense_task_for_mode(std::string_view mode){
    if(mode=="analyze_seg")return DenseTask::seg;
    if(mode=="analyze_depth")return DenseTask::depth;
    if(mode=="analyze_normal")return DenseTask::normal;
    return {};
}
inline void prepare_dense_surface(DensePublication& pub,const std::vector<uint8_t>& rgb){
    const auto& m=pub.map;
    const int channels=pub.task==DenseTask::normal?3:1;
    if(m.status!=Status::success||!dense_dimensions(m.width,m.height)||m.channels!=channels||
       m.values.size()!=size_t(m.width)*m.height*channels||rgb.size()!=size_t(m.width)*m.height*3)
        throw std::runtime_error("Invalid dense source/map pairing");
    const size_t n=size_t(m.width)*m.height;
    pub.photo_rgba.resize(n*4);
    for(size_t i=0;i<n;i++){
        std::copy_n(rgb.data()+i*3,3,pub.photo_rgba.data()+i*4);
        pub.photo_rgba[i*4+3]=255;
    }
    pub.normal_rgba.clear();
    if(pub.task==DenseTask::normal){
        pub.normal_rgba.resize(n*4);
        for(size_t i=0;i<n;i++){
            std::copy_n(m.values.data()+i*3,3,pub.normal_rgba.data()+i*4);
            pub.normal_rgba[i*4+3]=1.f;
        }
    }
}
// Display only: aspect-preserving 512x512 RGB preview, opaque black bars.
// Native numeric results remain at input dimensions.
inline std::vector<uint8_t> dense_preview(const DensePublication& pub){
    const auto& m=pub.map;
    const int channels=pub.task==DenseTask::normal?3:1;
    dense_channels(pub.task);
    if(m.status!=Status::success||!dense_dimensions(m.width,m.height)||m.channels!=channels||
       m.values.size()!=size_t(m.width)*m.height*channels)
        throw std::runtime_error("Invalid dense publication");
    float lo=std::numeric_limits<float>::infinity(),hi=-lo;
    for(float v:m.values){
        if(!std::isfinite(v)||(pub.task==DenseTask::seg&&(v<0||v>12||std::floor(v)!=v))||
           (pub.task==DenseTask::depth&&v<=0))throw std::runtime_error("Invalid dense map value");
        lo=std::min(lo,v);hi=std::max(hi,v);
    }
    constexpr uint8_t palette[13][3]={{230,159,0},{204,121,167},{240,228,186},{213,94,0},{166,118,82},{86,180,233},{0,158,115},{240,200,60},{180,70,110},{120,90,200},{40,40,40},{200,205,215},{110,200,230}};
    const int scale=std::max(m.width,m.height);
    int w=std::max(1,(512*m.width+scale/2)/scale),h=std::max(1,(512*m.height+scale/2)/scale);
    int ox=(512-w)/2,oy=(512-h)/2;
    std::vector<uint8_t> rgb(512*512*3);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int sx=std::min(m.width-1,(2*x+1)*m.width/(2*w)),sy=std::min(m.height-1,(2*y+1)*m.height/(2*h));
        size_t src=size_t(sy)*m.width+sx,dst=(size_t(oy+y)*512+ox+x)*3;
        if(pub.task==DenseTask::seg)std::copy_n(palette[int(m.values[src])],3,rgb.begin()+dst);
        else if(pub.task==DenseTask::depth){
            auto v=hi-lo>1e-6f?uint8_t(std::lround(std::clamp((hi-m.values[src])/(hi-lo),0.f,1.f)*255.f)):uint8_t(0);
            std::fill_n(rgb.begin()+dst,3,v);
        }else for(int c=0;c<3;c++)rgb[dst+c]=uint8_t(std::lround((std::clamp(m.values[3*src+c],-1.f,1.f)+1.f)*127.5f));
    }
    return rgb;
}
}
