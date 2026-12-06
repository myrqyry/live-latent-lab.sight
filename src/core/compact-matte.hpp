#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sight {
// Worker-owned cache; output storage remains owned by the caller.
class CompactMatteSampler {
    struct Coordinate {uint32_t lo,hi;float weight;};
    std::vector<Coordinate> xs_;
    uint32_t source_w_=0,dest_w_=0;
    size_t rebuilds_=0;
public:
    size_t axis_rebuilds() const {return rebuilds_;}
// Keep the public v1 matte bounded independently of render quality.
void prepare(const std::vector<uint8_t>&mask,
                  uint32_t w,uint32_t h,uint32_t sw,uint32_t sh,std::vector<uint8_t>&result)
{
    if(w==sw&&h==sh){result.clear();return;}
    result.resize(size_t(sw)*sh);
    if(source_w_!=w||dest_w_!=sw){
        xs_.resize(sw);
        for(uint32_t x=0;x<sw;++x){
            const float fx=sw>1?float(x)*float(w-1)/float(sw-1):float(w-1)*.5f;
            const auto x0=std::min(uint32_t(fx),w-1),x1=std::min(x0+1,w-1);
            xs_[x]={x0,x1,fx-x0};
        }
        source_w_=w;dest_w_=sw;++rebuilds_;
    }
    for(uint32_t y=0;y<sh;++y){
        const float fy=sh>1?float(y)*float(h-1)/float(sh-1):float(h-1)*.5f;
        const auto y0=std::min(uint32_t(fy),h-1),y1=std::min(y0+1,h-1);
        const float dy=fy-y0;
        for(uint32_t x=0;x<sw;++x){
            const auto [x0,x1,dx]=xs_[x];
            const float top=mask[size_t(y0)*w+x0]*(1-dx)+mask[size_t(y0)*w+x1]*dx;
            const float bot=mask[size_t(y1)*w+x0]*(1-dx)+mask[size_t(y1)*w+x1]*dx;
            result[size_t(y)*sw+x]=uint8_t(std::clamp(std::lround(top*(1-dy)+bot*dy),0L,255L));
        }
    }
}
};
}
