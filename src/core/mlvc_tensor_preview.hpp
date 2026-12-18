#pragma once
#include "core/mlvc_client.hpp"
#include <cmath>
namespace sight::mlvc {
// Signed zero-centred visualization, not a reconstruction or model output.
inline bool preview_tensor(const TensorSnapshot& t,uint32_t channel,float range,
                           uint32_t width,uint32_t height,std::vector<uint8_t>& rgba){
    rgba.clear();
    const auto& h=t.header;
    const uint32_t size=h.dtype==mlvc_live::Int32?4:h.dtype==mlvc_live::Float16?2:0;
    if(!size||!h.channels||h.channels>96||!h.width||!h.height||h.width>128||h.height>128||
       uint64_t(h.channels)*h.height*h.width*size!=t.bytes.size()||h.bytes!=t.bytes.size()||
       !width||!height||width>960||height>544||!std::isfinite(range)||range<=0)return false;
    channel=std::min(channel,h.channels-1);
    std::vector<uint8_t> cells(size_t(h.height)*h.width*4);
    for(size_t i=0;i<size_t(h.height)*h.width;++i){
        const auto offset=(size_t(channel)*h.height*h.width+i)*size;
        float v;
        if(size==4){int32_t n;std::memcpy(&n,t.bytes.data()+offset,4);v=float(n);}
        else{
            uint16_t bits;std::memcpy(&bits,t.bytes.data()+offset,2);
            unsigned exponent=(bits>>10)&31,mantissa=bits&1023;
            if(exponent==31)return false;
            v=std::ldexp(float(mantissa+(exponent?1024:0)),exponent?int(exponent)-25:-24);
            if(bits&0x8000)v=-v;
        }
        const float signed_value=std::clamp(v/range,-1.f,1.f);
        // Negative blue, zero neutral gray, positive warm orange.
        const float a=std::abs(signed_value);
        const unsigned r=signed_value<0?35:255,g=signed_value<0?100:150,b=signed_value<0?255:35;
        cells[i*4]=uint8_t(std::lround(128+(float(r)-128)*a));
        cells[i*4+1]=uint8_t(std::lround(128+(float(g)-128)*a));
        cells[i*4+2]=uint8_t(std::lround(128+(float(b)-128)*a));
        cells[i*4+3]=255;
    }
    rgba.resize(size_t(width)*height*4);
    for(uint32_t y=0;y<height;++y)for(uint32_t x=0;x<width;++x){
        auto src=(size_t(y*h.height/height)*h.width+x*h.width/width)*4;
        std::memcpy(rgba.data()+(size_t(y)*width+x)*4,cells.data()+src,4);
    }
    return true;
}
}
