#pragma once
#include <algorithm>
#include <chrono>
#include <limits>
#include <functional>
#include "flow-matte.hpp"
#include "sight_flow_v1.h"
#include <cmath>
#include <cstdint>
#include <vector>

namespace sight {
// Common unwarped stabilization kernel; callers own history and validate
// geometry/age. Preserves the original motion and alpha disagreement gates.
inline size_t blend_stationary_matte(std::vector<uint8_t>&alpha,const std::vector<uint8_t>&rgb,
    const std::vector<uint8_t>&previous_alpha,const std::vector<uint8_t>&previous_rgb,float retention)
{
    const size_t count=alpha.size();
    if(!(retention>0)||previous_alpha.size()!=count||rgb.size()!=count*3||previous_rgb.size()!=count*3)return 0;
    retention=std::min(retention,.9f);
    size_t blended=0;
    for(size_t i=0;i<count;++i){
        int motion=0;
        for(size_t c=0;c<3;++c)
            motion=std::max(motion,std::abs(int(rgb[i*3+c])-int(previous_rgb[i*3+c])));
        if(motion<=24&&std::abs(int(alpha[i])-int(previous_alpha[i]))<=64){
            ++blended;
            alpha[i]=uint8_t(std::lround(alpha[i]*(1.f-retention)+previous_alpha[i]*retention));
        }
    }
    return blended;
}

// Small integer translations only. Compare every candidate on the same
// bounded grid; reject weak, large-error and ambiguous matches.
struct MatteTranslation { bool valid=false; int dx=0,dy=0; };
inline MatteTranslation matte_translation(const std::vector<uint8_t>&previous,
    const std::vector<uint8_t>&current,unsigned w,unsigned h)
{
    const size_t n=size_t(w)*h;
    if(!w||!h||w>1280||h>1280||previous.size()!=3*n||current.size()!=3*n)return {};
    if(previous==current)return {true,0,0};
    constexpr int radius=4;
    if(w<=2*radius||h<=2*radius)
        return {flow_stationary(previous,current,w,h),0,0};
    const unsigned sx=std::max(1u,(w-2*radius+31)/32);
    const unsigned sy=std::max(1u,(h-2*radius+31)/32);
    double best=std::numeric_limits<double>::infinity(),second=best,zero=best;
    int bx=0,by=0;
    for(int dy=-radius;dy<=radius;++dy)for(int dx=-radius;dx<=radius;++dx){
        uint64_t sum=0,count=0;
        for(unsigned y=radius;y<h-radius;y+=sy)for(unsigned x=radius;x<w-radius;x+=sx){
            const size_t i=(size_t(y)*w+x)*3;
            const size_t j=(size_t(int(y)+dy)*w+unsigned(int(x)+dx))*3;
            int error=0;
            for(unsigned c=0;c<3;++c)error=std::max(error,std::abs(int(current[i+c])-int(previous[j+c])));
            sum+=error;++count;
        }
        const double score=double(sum)/count;
        if(!dx&&!dy)zero=score;
        if(score<best){second=best;best=score;bx=dx;by=dy;}
        else second=std::min(second,score);
    }
    if((bx||by)&&best<=12.0&&zero-best>=.5&&best<=zero*.8&&second-best>=.2)
        return {true,bx,by};
    // No defensible translation: blend unwarped only for a globally
    // stationary/relit image. In other cases use fresh alpha.
    return {flow_stationary(previous,current,w,h),0,0};
}

// Worker-owned, bounded history at inference resolution. Never blends over
// large mask changes or changed source pixels; no graphics readback needed.
class SubjectMatteHistory {
    std::vector<uint8_t> previous_alpha_, previous_rgb_, raw_next_;
    uint32_t width_ = 0, height_ = 0;
    bool aligned_=false,local_=false;
    std::chrono::steady_clock::time_point captured_{};
public:
    void reset() {
        previous_alpha_.clear();
        previous_rgb_.clear();raw_next_.clear();
        width_ = height_ = 0;aligned_=local_=false;captured_={};
    }

    size_t apply(std::vector<uint8_t>& alpha, const std::vector<uint8_t>& rgb,
               uint32_t width, uint32_t height, float retention) {
        const size_t count = size_t(width) * height;
        if (!(retention > 0.f) || !count || alpha.size()!=count || rgb.size()!=count*3) {
            reset();
            return 0;
        }
        size_t blended=0;
        if(!aligned_&&width_==width&&height_==height)
            blended=blend_stationary_matte(alpha,rgb,previous_alpha_,previous_rgb_,retention);
        aligned_=local_=false;width_=width; height_=height;
        previous_alpha_=alpha;
        previous_rgb_=rgb;
        return blended;
    }

    // Opt-in two-frame history. Retain raw newest alpha. A caller may
    // supply a bounded confidence-qualified normalized backward field.
    template<class Estimate>
    size_t apply_motion(std::vector<uint8_t>& alpha,const std::vector<uint8_t>& rgb,
        uint32_t w,uint32_t h,float retention,std::chrono::steady_clock::time_point captured,
        bool local,Estimate estimate){
        const size_t n=size_t(w)*h;
        if(!std::isfinite(retention)||!(retention>0)||!w||!h||w>1280||h>1280||
           alpha.size()!=n||rgb.size()!=3*n){reset();return 0;}
        retention=std::min(retention,.9f);
        size_t blended=0;
        raw_next_.assign(alpha.begin(),alpha.end());
        if(aligned_&&local_==local&&w==width_&&h==height_&&captured>captured_&&
           captured-captured_<=std::chrono::milliseconds(500)){
            sight_flow_v1 field{};
            // Exact stationary input skips DIS. Otherwise local mode
            // uses confidence-qualified cells, not a global guess.
            const bool stationary=previous_rgb_==rgb;
            const bool dense=local&&!stationary&&estimate(previous_rgb_,rgb,w,h,field);
            const auto shift=dense?MatteTranslation{}:matte_translation(previous_rgb_,rgb,w,h);
            if(dense||shift.valid)for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
                float px=float(x)+shift.dx,py=float(y)+shift.dy,weight=retention;
                if(dense){
                    // Nearest confidence cell prevents interpolation
                    // across independently moving or invalid regions.
                    const unsigned cx=std::min(SIGHT_FLOW_WIDTH-1,unsigned(uint64_t(x)*SIGHT_FLOW_WIDTH/w));
                    const unsigned cy=std::min(SIGHT_FLOW_HEIGHT-1,unsigned(uint64_t(y)*SIGHT_FLOW_HEIGHT/h));
                    const auto c=field.cells[cy*SIGHT_FLOW_WIDTH+cx];
                    if(!std::isfinite(c.confidence)||c.confidence<.5f||
                       !std::isfinite(c.dx)||!std::isfinite(c.dy)||
                       std::abs(c.dx)>.25f||std::abs(c.dy)>.25f)continue;
                    px=x+c.dx*w;py=y+c.dy*h;
                    weight*=std::min(c.confidence,1.f);
                }
                if(!(px>=0&&py>=0&&px<=w-1&&py<=h-1))continue;
                const size_t i=size_t(y)*w+x;
                const size_t j=size_t(unsigned(py))*w+unsigned(px);
                const float old=dense?flow_sample(previous_alpha_.data(),w,h,px,py):previous_alpha_[j];
                if(std::abs(float(alpha[i])-old)>64)continue;
                const int correction=std::clamp(int(std::lround((old-alpha[i])*weight)),-6,6);
                if(!correction)continue;
                float error=0;
                for(unsigned c=0;c<3;++c)error=std::max(error,std::abs(rgb[3*i+c]-(dense?flow_sample(previous_rgb_.data(),w,h,px,py,3,c):previous_rgb_[3*j+c])));
                if(error>24)continue;
                const auto value=uint8_t(int(alpha[i])+correction);
                if(value!=alpha[i]){alpha[i]=value;++blended;}
            }
        }
        previous_alpha_.swap(raw_next_);previous_rgb_=rgb;
        aligned_=true;local_=local;width_=w;height_=h;captured_=captured;
        return blended;
    }
    size_t apply_aligned(std::vector<uint8_t>& alpha,const std::vector<uint8_t>& rgb,
        uint32_t w,uint32_t h,float retention,std::chrono::steady_clock::time_point captured){
        return apply_motion(alpha,rgb,w,h,retention,captured,false,
            [](const auto&,const auto&,unsigned,unsigned,sight_flow_v1&){return false;});
    }
    template<class Estimate>
    size_t apply_local(std::vector<uint8_t>& alpha,const std::vector<uint8_t>& rgb,
        uint32_t w,uint32_t h,float retention,std::chrono::steady_clock::time_point captured,
        Estimate& estimate){
        return apply_motion(alpha,rgb,w,h,retention,captured,true,std::ref(estimate));
    }
};
}
