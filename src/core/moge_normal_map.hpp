#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sight {
inline constexpr int moge_edge=448;
// Exact pinned export: normals, scale, points, validity. Camera-space
// vectors are encoded as (x, y, -z) so camera-facing normals are blue.
inline bool moge_normal_map(const std::vector<std::vector<float>>& tensors,
                            const std::vector<uint8_t>& rgba,uint32_t w,uint32_t h,
                            std::vector<uint8_t>& output)
{
    constexpr size_t n=size_t(moge_edge)*moge_edge;
    if(!w||!h||w>8192||h>8192||rgba.size()!=size_t(w)*h*4||
       tensors.size()!=4||tensors[0].size()!=n*3||tensors[1].size()!=1||
       tensors[2].size()!=n*3||tensors[3].size()!=n)return false;
    cv::Mat normal(moge_edge,moge_edge,CV_32FC3,cv::Scalar(0,0,0));
    cv::Mat valid(moge_edge,moge_edge,CV_32FC1,cv::Scalar(0));
    auto* normals=normal.ptr<cv::Vec3f>();auto* weights=valid.ptr<float>();
    for(size_t i=0;i<n;++i){
        const float mask=tensors[3][i];
        const cv::Vec3f v(tensors[0][3*i],tensors[0][3*i+1],tensors[0][3*i+2]);
        if(!std::isfinite(mask)||mask<0||mask>1.001f||
           !std::isfinite(v[0])||!std::isfinite(v[1])||!std::isfinite(v[2]))return false;
        if(mask<=.5f)continue;
        const float length=std::sqrt(v.dot(v));
        if(!std::isfinite(length)||length<.9f||length>1.1f)return false;
        normals[i]=v*(1.f/length);weights[i]=1.f;
    }
    // Resize only valid vectors, then normalize again. Avoid treating
    // masked black pixels as vectors pointing in another direction.
    // Sample the bounded model buffers directly. No full-resolution
    // float3/float1 allocation (important for 4K/8K source frames).
    struct Axis {int lo,hi;float t;};
    auto axis=[](uint32_t x,uint32_t size){
        const float p=std::clamp((x+.5f)*moge_edge/size-.5f,0.f,float(moge_edge-1));
        const int lo=int(p);return Axis{lo,std::min(lo+1,moge_edge-1),p-lo};
    };
    std::vector<Axis> xs(w);
    for(uint32_t x=0;x<w;++x)xs[x]=axis(x,w);
    std::vector<uint8_t> next(rgba.size(),0);
    auto encode=[](float x){return uint8_t(std::lround(std::clamp(.5f*x+.5f,0.f,1.f)*255.f));};
    for(uint32_t y=0;y<h;++y){
        const auto ay=axis(y,h);
        const auto* top=normals+size_t(ay.lo)*moge_edge;
        const auto* bottom=normals+size_t(ay.hi)*moge_edge;
        const auto* wt=weights+size_t(ay.lo)*moge_edge;
        const auto* wb=weights+size_t(ay.hi)*moge_edge;
        for(uint32_t x=0;x<w;++x){
            const auto ax=xs[x];const size_t i=size_t(y)*w+x;
            next[i*4+3]=rgba[i*4+3];
            const float coverage=(wt[ax.lo]*(1-ax.t)+wt[ax.hi]*ax.t)*(1-ay.t)+
                                 (wb[ax.lo]*(1-ax.t)+wb[ax.hi]*ax.t)*ay.t;
            if(coverage<.5f)continue;
            const auto v=(top[ax.lo]*(1-ax.t)+top[ax.hi]*ax.t)*(1-ay.t)+
                         (bottom[ax.lo]*(1-ax.t)+bottom[ax.hi]*ax.t)*ay.t;
            const float length=std::sqrt(v.dot(v));
            if(length<1e-5f)continue;
            next[i*4]=encode(v[0]/length);
            next[i*4+1]=encode(v[1]/length);
            next[i*4+2]=encode(-v[2]/length);
        }
    }
    output.swap(next);return true;
}
}
