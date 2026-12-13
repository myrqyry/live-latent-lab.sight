#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>

namespace sight {
// Reversible linear YCoCg in 8-bit channel units. Chroma has signed range.
inline cv::Vec3f temporal_ycocg(const cv::Vec4b& p) noexcept {
    const float r=p[0],g=p[1],b=p[2];
    return {(r+2*g+b)*.25f,(r-b)*.5f,(-r+2*g-b)*.25f};
}
inline cv::Vec3f temporal_rgb(cv::Vec3f p) noexcept {
    return {p[0]+p[1]-p[2],p[0]+p[2],p[0]-p[1]-p[2]};
}
// Clip history toward the center of the local variance box, preserving
// its color-space direction rather than independently clamping channels.
// Only current, opaque neighborhood samples contribute to statistics.
inline cv::Vec3f clip_temporal_history(const cv::Mat& current,int x,int y,
                                      const cv::Vec4b& history,float sigma) noexcept {
    const auto raw=cv::Vec3f(history[0],history[1],history[2]);
    if(!(sigma>0)||!std::isfinite(sigma))return raw;
    cv::Vec3f mean(0,0,0),sq(0,0,0);
    const auto center=temporal_ycocg(current.at<cv::Vec4b>(y,x));
    for(int dy=-1;dy<=1;++dy){
        const auto* row=current.ptr<cv::Vec4b>(std::clamp(y+dy,0,current.rows-1));
        for(int dx=-1;dx<=1;++dx){
            const auto& p=row[std::clamp(x+dx,0,current.cols-1)];
            const auto c=p[3]==255?temporal_ycocg(p):center;
            mean+=c;sq+=c.mul(c);
        }
    }
    mean*=1.f/9;sq*=1.f/9;
    const auto delta=temporal_ycocg(history)-mean;
    float scale=1.f;
    for(int k=0;k<3;++k){
        // Leave a small quantization/noise floor even on a flat patch.
        const float extent=std::max(2.f,sigma*std::sqrt(std::max(0.f,sq[k]-mean[k]*mean[k])));
        if(std::abs(delta[k])>extent)scale=std::min(scale,extent/std::abs(delta[k]));
    }
    return scale==1.f?raw:temporal_rgb(mean+delta*scale);
}
}
