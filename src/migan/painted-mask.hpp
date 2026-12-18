#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <charconv>
#include <optional>
#include <string>
#include <string_view>

namespace sight::migan {
constexpr int mask_side=128;
struct MaskBounds { int left,top,right,bottom; };
struct PaintedMask {
    unsigned source_width=0,source_height=0;
    bool matches(unsigned w,unsigned h) const { return w==source_width&&h==source_height; }
    std::array<uint8_t,mask_side*mask_side> pixels{};
    bool operator==(const PaintedMask&) const=default;
    void dab(int cx,int cy,int radius,bool ink) {
        radius=std::clamp(radius,1,mask_side);
        for(int y=std::max(0,cy-radius);y<=std::min(mask_side-1,cy+radius);++y)
            for(int x=std::max(0,cx-radius);x<=std::min(mask_side-1,cx+radius);++x)
                if((x-cx)*(x-cx)+(y-cy)*(y-cy)<=radius*radius)
                    pixels[size_t(y)*mask_side+x]=ink?255:0;
    }
    bool at_uv(double x,double y) const {
        if(!(x>=0&&x<1&&y>=0&&y<1))return false;
        return pixels[size_t(y*mask_side)*mask_side+size_t(x*mask_side)]!=0;
    }
    std::optional<MaskBounds> bounds() const {
        MaskBounds b{mask_side,mask_side,0,0};
        for(int y=0;y<mask_side;++y)for(int x=0;x<mask_side;++x)
            if(pixels[size_t(y)*mask_side+x]){
                b.left=std::min(b.left,x);b.top=std::min(b.top,y);
                b.right=std::max(b.right,x+1);b.bottom=std::max(b.bottom,y+1);
            }
        if(b.left>=b.right)return {};
        return b;
    }
};
inline std::string save_mask(const PaintedMask& mask) {
    if(!mask.bounds()||!mask.source_width||!mask.source_height||mask.source_width>8192||mask.source_height>8192)return {};
    auto value="v1:"+std::to_string(mask.source_width)+"x"+std::to_string(mask.source_height)+":";
    value.reserve(value.size()+mask.pixels.size()/4);
    for(size_t i=0;i<mask.pixels.size();i+=4){
        int nibble=0;for(int bit=0;bit<4;++bit)nibble|=(mask.pixels[i+bit]!=0)<<bit;
        value.push_back("0123456789abcdef"[nibble]);
    }
    return value;
}
inline std::optional<PaintedMask> load_mask(std::string_view text) {
    if(text.size()>20+mask_side*mask_side/4||!text.starts_with("v1:"))return {};
    const auto end=text.find(':',3);
    if(end==std::string_view::npos||text.size()-end-1!=mask_side*mask_side/4)return {};
    const auto split=text.find('x',3);
    if(split==std::string_view::npos||split>=end)return {};
    PaintedMask mask;
    auto dim=[&](size_t lo,size_t hi,unsigned& out){
        const auto* front=text.data()+lo;const auto* tail=text.data()+hi;
        const auto result=std::from_chars(front,tail,out);
        return result.ec==std::errc{}&&result.ptr==tail&&out>0&&out<=8192;
    };
    if(!dim(3,split,mask.source_width)||!dim(split+1,end,mask.source_height))return {};
    for(size_t i=end+1;i<text.size();++i) {
        const auto n=std::string_view("0123456789abcdef").find(text[i]);
        if(n==std::string_view::npos)return {};
        for(int bit=0;bit<4;++bit)mask.pixels[(i-end-1)*4+bit]=(n&(1u<<bit))?255:0;
    }
    if(!mask.bounds())return {};
    return mask;
}
}
