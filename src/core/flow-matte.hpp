#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <atomic>
#include <thread>

namespace sight {
// A bounded, exposure-compensated texture-change estimate. Affine luma
// differences are cheap to recognize and should not be warped as motion.
// Conservative thresholds deliberately choose flow for ambiguous inputs.
inline bool flow_stationary(const std::vector<uint8_t>&prev,const std::vector<uint8_t>&cur,
                            unsigned w,unsigned h)
{
    const size_t n=size_t(w)*h;
    if(!w||!h||w>1280||h>1280||prev.size()!=3*n||cur.size()!=3*n)return false;
    const unsigned gw=std::min(w,64u),gh=std::min(h,64u);
    const unsigned count=gw*gh;
    std::array<float,4096> a,b;
    double sa=0,sb=0,saa=0,sab=0;
    unsigned i=0;
    for(unsigned y=0;y<gh;++y)for(unsigned x=0;x<gw;++x){
        const size_t sy=uint64_t(2*y+1)*h/(2*gh),sx=uint64_t(2*x+1)*w/(2*gw);
        const auto j=(sy*w+sx)*3;
        a[i]=(prev[j]+prev[j+1]+prev[j+2])/3.f;
        b[i]=(cur[j]+cur[j+1]+cur[j+2])/3.f;
        sa+=a[i];sb+=b[i];saa+=a[i]*a[i];sab+=a[i]*b[i];++i;
    }
    const double variance=saa-sa*sa/count;
    const double slope=variance>1?std::clamp((sab-sa*sb/count)/variance,.5,1.5):1.;
    const double offset=(sb-slope*sa)/count;
    // Big global jumps are not considered ordinary lighting changes.
    if(std::abs(offset)>32)return false;
    double sum=0;unsigned changed=0;
    for(i=0;i<count;++i){
        const double err=std::abs(b[i]-(a[i]*slope+offset));
        sum+=err;changed+=err>6;
    }
    return sum/count<=1.25&&double(changed)/count<=.01;
}

// Sample a planar flow field or interleaved image using pixel coordinates.
template<class T>
inline float flow_sample(const T* p,unsigned w,unsigned h,float x,float y,
                         unsigned stride=1,unsigned channel=0)
{
    x=std::clamp(x,0.f,float(w-1));y=std::clamp(y,0.f,float(h-1));
    const unsigned x0=unsigned(x),y0=unsigned(y),x1=std::min(x0+1,w-1),y1=std::min(y0+1,h-1);
    const float dx=x-x0,dy=y-y0;
    auto at=[&](unsigned a,unsigned b){return float(p[(size_t(b)*w+a)*stride+channel]);};
    return (at(x0,y0)*(1-dx)+at(x1,y0)*dx)*(1-dy)+(at(x0,y1)*(1-dx)+at(x1,y1)*dx)*dy;
}

// Reuse exactly the same bilinear coordinates for all planes of a
// sample. Keep arithmetic order identical to flow_sample.
struct MatteSampleAxis {
    unsigned lo,hi;
    float weight;
};
inline MatteSampleAxis matte_sample_axis(float at,unsigned extent){
    at=std::clamp(at,0.f,float(extent-1));
    const unsigned lo=unsigned(at);
    return {lo,std::min(lo+1,extent-1),at-lo};
}
struct MatteSample {
    size_t a,b,c,d;
    float dx,dy;
    MatteSample(unsigned w,MatteSampleAxis x,MatteSampleAxis y)
        :a(size_t(y.lo)*w+x.lo),b(size_t(y.lo)*w+x.hi),
         c(size_t(y.hi)*w+x.lo),d(size_t(y.hi)*w+x.hi),
         dx(x.weight),dy(y.weight){}
    template<unsigned Stride=1,class T>
    float read(const T* p,unsigned channel=0) const {
        return (float(p[a*Stride+channel])*(1-dx)+float(p[b*Stride+channel])*dx)*(1-dy)
            +(float(p[c*Stride+channel])*(1-dx)+float(p[d*Stride+channel])*dx)*dy;
    }
};
// One helper team per plugin module. Competing workers immediately use
// their own serial path; neither the graphics thread nor another filter waits.
class MatteWarpParallelLease {
    inline static std::atomic_flag busy_=ATOMIC_FLAG_INIT;
    bool owns_=false;
public:
    explicit MatteWarpParallelLease(bool requested) noexcept
        :owns_(requested&&!busy_.test_and_set(std::memory_order_acquire)){}
    ~MatteWarpParallelLease(){if(owns_)busy_.clear(std::memory_order_release);}
    MatteWarpParallelLease(const MatteWarpParallelLease&)=delete;
    MatteWarpParallelLease& operator=(const MatteWarpParallelLease&)=delete;
    bool owns()const noexcept{return owns_;}
};

struct MatteWarpScratch {
    unsigned last_threads=1;
    std::vector<float> gate;
    std::vector<MatteSampleAxis> xs,ys;
    unsigned w=0,h=0,fw=0,fh=0;
    void prepare(unsigned width,unsigned height,unsigned grid_w,unsigned grid_h){
        if(w!=width||fw!=grid_w){
            xs.resize(width);
            for(unsigned x=0;x<width;++x)
                xs[x]=matte_sample_axis((x+.5f)*grid_w/width-.5f,grid_w);
            w=width;fw=grid_w;
        }
        if(h!=height||fh!=grid_h){
            ys.resize(height);
            for(unsigned y=0;y<height;++y)
                ys[y]=matte_sample_axis((y+.5f)*grid_h/height-.5f,grid_h);
            h=height;fh=grid_h;
        }
        gate.resize(size_t(fw)*fh);
    }
};

// Longpipe backward flow uses BASE resolution pixels, not grid or canvas
// pixels. This conservative, independently authored gate is not SDK parity.
// Fresh alpha is authoritative: reject out-of-bounds, divergent motion,
// incompatible RGB or large matte disagreement. Never propagate alone.
inline size_t warp_matte(std::vector<uint8_t>&alpha,const std::vector<uint8_t>&rgb,
    const std::vector<uint8_t>&prev,const std::vector<uint8_t>&prgb,
    unsigned w,unsigned h,const std::vector<float>&flow,unsigned fw,unsigned fh,
    unsigned bw,unsigned bh,float retention,MatteWarpScratch& scratch)
{
    scratch.last_threads=1;
    const size_t n=size_t(w)*h,fn=size_t(fw)*fh;
    if(!w||!h||!fw||!fh||!bw||!bh||w>1280||h>1280||fw>320||fh>320||
       !(retention>0)||alpha.size()!=n||prev.size()!=n||rgb.size()!=3*n||
       prgb.size()!=3*n||flow.size()!=2*fn||
       !std::all_of(flow.begin(),flow.end(),[](float v){return std::isfinite(v);}))return 0;
    retention=std::min(retention,.9f);
    const float sx=float(w)/bw,sy=float(h)/bh;
    // Prepare bounded flow-grid gates once, not a divergence calculation per
    // high-resolution output pixel.
    scratch.prepare(w,h,fw,fh);
    auto& gate=scratch.gate;
    const auto*dx=flow.data();const auto*dy=dx+fn;
    for(unsigned y=0;y<fh;++y)for(unsigned x=0;x<fw;++x){
        const size_t i=size_t(y)*fw+x;
        unsigned l=x?x-1:x,r=std::min(x+1,fw-1),u=y?y-1:y,d=std::min(y+1,fh-1);
        const float divx=r==l?0:(dx[size_t(y)*fw+r]-dx[size_t(y)*fw+l])*float(fw)/bw/(r-l);
        const float divy=d==u?0:(dy[size_t(d)*fw+x]-dy[size_t(u)*fw+x])*float(fh)/bh/(d-u);
        const float magnitude=std::hypot(dx[i],dy[i]);
        const float divergence=std::abs(divx)+std::abs(divy);
        gate[i]=std::max(0.f,1-magnitude/12)*std::max(0.f,1-divergence);
    }
    auto rows=[&](unsigned begin,unsigned end) noexcept ->size_t{
        size_t changed=0;
        for(unsigned y=begin;y<end;++y)for(unsigned x=0;x<w;++x){
            const size_t i=size_t(y)*w+x;
            const MatteSample grid(fw,scratch.xs[x],scratch.ys[y]);
            const float weight=retention*grid.read(gate.data());
            if(!(weight>0))continue;
            const float px=x+sx*grid.read(dx),py=y+sy*grid.read(dy);
            if(!(px>=0&&py>=0&&px<=w-1&&py<=h-1))continue;
            const MatteSample sample(w,matte_sample_axis(px,w),matte_sample_axis(py,h));
            const float old=sample.read(prev.data());
            if(std::abs(old-alpha[i])>64)continue;
            const auto value=uint8_t(std::clamp(std::lround(alpha[i]*(1-weight)+old*weight),0L,255L));
            if(value==alpha[i])continue; // no need to sample three RGB planes
            float delta=0;
            for(unsigned c=0;c<3;++c)
                delta=std::max(delta,std::abs(rgb[3*i+c]-sample.read<3>(prgb.data(),c)));
            if(delta>24)continue;
            ++changed;alpha[i]=value;
        }
        return changed;
    };
    // Large jobs on CPUs with spare logical cores can borrow at most
    // three helpers. Aliased alpha/history must keep serial ordering.
    static const unsigned hw=std::thread::hardware_concurrency();
    unsigned count=hw>=8?4u:hw>=4?2u:1u;
    if(n<200000||h<count||&alpha==&prev)count=1;
    MatteWarpParallelLease lease(count>1);
    if(!lease.owns())return rows(0,h);
    std::array<size_t,4> results{};
    struct JoinedWorkers {
        std::array<std::thread,3> threads;
        ~JoinedWorkers(){for(auto& t:threads)if(t.joinable())t.join();}
    } workers;
    unsigned launched=1;
    // If thread creation fails, process the unlaunched disjoint bands
    // locally. Every launched helper is joined before returning.
    try{
        for(;launched<count;++launched){
            const unsigned k=launched;
            workers.threads[k-1]=std::thread([&,k]{results[k]=rows(h*k/count,h*(k+1)/count);});
        }
    }catch(...){}
    scratch.last_threads=launched;
    results[0]=rows(0,h/count);
    for(unsigned k=launched;k<count;++k)
        results[k]=rows(h*k/count,h*(k+1)/count);
    for(unsigned k=1;k<launched;++k)workers.threads[k-1].join();
    size_t changed=0;
    for(unsigned k=0;k<count;++k)changed+=results[k];
    return changed;
}
inline size_t warp_matte(std::vector<uint8_t>&alpha,const std::vector<uint8_t>&rgb,
    const std::vector<uint8_t>&prev,const std::vector<uint8_t>&prgb,
    unsigned w,unsigned h,const std::vector<float>&flow,unsigned fw,unsigned fh,
    unsigned bw,unsigned bh,float retention)
{
    MatteWarpScratch scratch;
    return warp_matte(alpha,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,retention,scratch);
}

}
