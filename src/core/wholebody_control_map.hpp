#pragma once
#include "tracking_overlay.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
namespace sight {
// Use the established COCO WholeBody topology/confidence admission.
// Monochrome map, not OpenPose-format or ControlNet Aux parity.
inline bool wholebody_control_map(const std::vector<uint8_t>& rgba,uint32_t w,uint32_t h,
                                  const TrackingData& data,std::vector<uint8_t>& output)
{
    if(!w||!h||w>8192||h>8192||rgba.size()!=size_t(w)*h*4||
       (!data.landmarks.empty()&&data.landmarks.size()!=133))return false;
    for(const auto& p:data.landmarks)
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.confidence)||
           p.x<0||p.x>1||p.y<0||p.y>1||p.confidence<0||p.confidence>1)return false;
    const double scale=std::min(1.,1024./std::max(w,h));
    const auto iw=std::max(1u,uint32_t(std::lround(w*scale)));
    const auto ih=std::max(1u,uint32_t(std::lround(h*scale)));
    auto overlay=draw_tracking_overlay(iw,ih,TrackingKind::WholeBody,data);
    if(overlay.size()!=size_t(iw)*ih*4)return false;
    cv::Mat gray,full;
    cv::extractChannel(cv::Mat(int(ih),int(iw),CV_8UC4,overlay.data()),gray,3);
    cv::resize(gray,full,cv::Size(int(w),int(h)),0,0,cv::INTER_LINEAR);
    std::vector<uint8_t> next(rgba.size());
    for(size_t i=0;i<size_t(w)*h;++i){
        next[i*4]=next[i*4+1]=next[i*4+2]=full.data[i];
        next[i*4+3]=rgba[i*4+3];
    }
    output.swap(next);return true;
}
}
