#include "core/cuda-warp-client.hpp"
#include <cstdio>
#include <random>
template<class T>
inline float reference_sample(const T* p,unsigned w,unsigned h,float x,float y,
                         unsigned stride=1,unsigned channel=0)
{
    x=std::clamp(x,0.f,float(w-1));y=std::clamp(y,0.f,float(h-1));
    const unsigned x0=unsigned(x),y0=unsigned(y),x1=std::min(x0+1,w-1),y1=std::min(y0+1,h-1);
    const float dx=x-x0,dy=y-y0;
    auto at=[&](unsigned a,unsigned b){return float(p[(size_t(b)*w+a)*stride+channel]);};
    return (at(x0,y0)*(1-dx)+at(x1,y0)*dx)*(1-dy)+(at(x0,y1)*(1-dx)+at(x1,y1)*dx)*dy;
}

// Longpipe backward flow uses BASE resolution pixels, not grid or canvas
// pixels. This conservative, independently authored gate is not SDK parity.
// Fresh alpha is authoritative: reject out-of-bounds, divergent motion,
// incompatible RGB or large matte disagreement. Never propagate alone.
inline size_t reference_warp(std::vector<uint8_t>&alpha,const std::vector<uint8_t>&rgb,
    const std::vector<uint8_t>&prev,const std::vector<uint8_t>&prgb,
    unsigned w,unsigned h,const std::vector<float>&flow,unsigned fw,unsigned fh,
    unsigned bw,unsigned bh,float retention)
{
    const size_t n=size_t(w)*h,fn=size_t(fw)*fh;
    if(!w||!h||!fw||!fh||!bw||!bh||w>1280||h>1280||fw>320||fh>320||
       !(retention>0)||alpha.size()!=n||prev.size()!=n||rgb.size()!=3*n||
       prgb.size()!=3*n||flow.size()!=2*fn||
       !std::all_of(flow.begin(),flow.end(),[](float v){return std::isfinite(v);}))return 0;
    retention=std::min(retention,.9f);
    const float sx=float(w)/bw,sy=float(h)/bh;
    // Prepare bounded flow-grid gates once, not a divergence calculation per
    // high-resolution output pixel.
    std::vector<float> gate(fn);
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
    size_t changed=0;
    for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
        const size_t i=size_t(y)*w+x;
        const float gx=(x+.5f)*fw/w-.5f,gy=(y+.5f)*fh/h-.5f;
        const float weight=retention*reference_sample(gate.data(),fw,fh,gx,gy);
        if(!(weight>0))continue;
        const float px=x+sx*reference_sample(dx,fw,fh,gx,gy),py=y+sy*reference_sample(dy,fw,fh,gx,gy);
        if(!(px>=0&&py>=0&&px<=w-1&&py<=h-1))continue;
        const float old=reference_sample(prev.data(),w,h,px,py);
        if(std::abs(old-alpha[i])>64)continue;
        const auto value=uint8_t(std::clamp(std::lround(alpha[i]*(1-weight)+old*weight),0L,255L));
        if(value==alpha[i])continue; // no need to sample three RGB planes
        float delta=0;
        for(unsigned c=0;c<3;++c)
            delta=std::max(delta,std::abs(rgb[3*i+c]-reference_sample(prgb.data(),w,h,px,py,3,c)));
        if(delta>24)continue;
        ++changed;alpha[i]=value;
    }
    return changed;
}
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failed: %s\n",#x);return 1;}}while(false)
static int warp_parity(const char* lib){
    sight::CudaWarpClient client;client.configure(lib);
    std::mt19937 rng(72);
    sight::MatteWarpScratch scratch;
    for(auto dims:{std::array<unsigned,6>{384,224,48,28,192,112},
        {640,400,64,40,256,160},{1280,768,80,48,320,192},{1024,512,64,32,256,128},
        {319,179,17,11,160,90},{1,17,1,3,1,9},{17,1,3,1,9,1}}){
        auto [w,h,fw,fh,bw,bh]=dims;
        const size_t n=size_t(w)*h,fn=size_t(fw)*fh;
        std::vector<uint8_t> prev(n),fresh(n),prgb(3*n),rgb(3*n),a,b;
        std::vector<float> flow(2*fn);
        for(int pattern=0;pattern<4;++pattern){
            for(size_t i=0;i<n;++i){
                prev[i]=uint8_t(rng());
                fresh[i]=uint8_t(std::clamp(int(prev[i])+int(rng()%31)-15,0,255));
                for(unsigned c=0;c<3;++c){
                    prgb[3*i+c]=uint8_t(pattern==0?100:rng());
                    rgb[3*i+c]=uint8_t(std::clamp(int(prgb[3*i+c])+int(rng()%31)-15,0,255));
                }
            }
            for(auto& v:flow)v=pattern==0?0.f:pattern==1?.25f:pattern==2?float(int(rng()%21)-10)/8.f:100.f;
            for(float retention:{.05f,.6f,.95f}){
                a=fresh;b=fresh;
                const auto count=reference_warp(a,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,retention);
                size_t got=0;CHECK(client.try_apply(b,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,retention,got));
                CHECK(a==b&&count==got);
                a=fresh;b=fresh;
                const auto alias_count=reference_warp(a,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,retention);
                got=0;CHECK(client.try_apply(b,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,retention,got));
                CHECK(a==b&&alias_count==got);
            }
        }
    }
    puts("WARP_PARITY cases=168 exact=1");
    return 0;
}
// Contending filters must not each create their own helper team.

int main(int argc,char**argv){return argc==2?warp_parity(argv[1]):2;}
