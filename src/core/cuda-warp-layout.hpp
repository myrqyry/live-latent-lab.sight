#pragma once
#include "flow-matte.hpp"
namespace sight {
// Only constructed after the sidecar has checked its bounded geometry.
// Separate input/output arenas retain natural alignment for typed loads.
struct WarpLayout {
    size_t fresh,rgb,prev,prgb,flow,gate,xs,ys,input_bytes;
    size_t out,counts,output_bytes;
    static size_t align(size_t n,size_t a){return (n+a-1)&~(a-1);}
    WarpLayout(unsigned w,unsigned h,unsigned fw,unsigned fh){
        const size_t n=size_t(w)*h,fn=size_t(fw)*fh,blocks=(n+255)/256;
        fresh=0;rgb=n;prev=rgb+3*n;prgb=prev+n;
        flow=align(prgb+3*n,alignof(float));gate=flow+2*fn*sizeof(float);
        xs=align(gate+fn*sizeof(float),alignof(MatteSampleAxis));ys=xs+w*sizeof(MatteSampleAxis);
        input_bytes=ys+h*sizeof(MatteSampleAxis);
        out=0;counts=align(n,alignof(unsigned));output_bytes=counts+blocks*sizeof(unsigned);
    }
};
}
