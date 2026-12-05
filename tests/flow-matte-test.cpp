#include "core/flow-matte.hpp"
#include "core/compact-matte.hpp"
#include "core/longpipe-flow.hpp"
#include <cstdio>
#include <limits>
#include <random>
#include <thread>
#include <chrono>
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
static int warp_parity(bool bench){
    using Clock=std::chrono::steady_clock;
    std::mt19937 rng(72);
    sight::MatteWarpScratch scratch;
    for(auto dims:{std::array<unsigned,6>{384,224,48,28,192,112},
        {640,400,64,40,256,160},{1280,768,80,48,320,192},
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
                const auto got=sight::warp_matte(b,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,retention,scratch);
                CHECK(a==b&&count==got);
            }
        }
        if(bench&&w>100&&h>100){
            for(auto& v:flow)v=.25f;
            std::fill(prgb.begin(),prgb.end(),100);
            std::fill(rgb.begin(),rgb.end(),105);
            std::vector<double> old,next;
            for(int round=0;round<7;++round){
                auto measure=[&](bool fast){
                    const auto start=Clock::now();
                    for(int i=0;i<8;++i){
                        if(fast){b=fresh;sight::warp_matte(b,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,.6f,scratch);}
                        else{a=fresh;reference_warp(a,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,.6f);}
                    }
                    return std::chrono::duration<double,std::milli>(Clock::now()-start).count()/8.;
                };
                if(round%2){old.push_back(measure(false));next.push_back(measure(true));}
                else{next.push_back(measure(true));old.push_back(measure(false));}
                CHECK(a==b);
            }
            std::sort(old.begin(),old.end());std::sort(next.begin(),next.end());
            printf("WARP_BENCH %ux%u old_ms=%.6f new_ms=%.6f exact=1\n",w,h,old[3],next[3]);
        }
    }
    puts("WARP_PARITY cases=72 exact=1");
    return 0;
}
// Contending filters must not each create their own helper team.
static int parallel_warp_test(){
    constexpr unsigned w=641,h=401,fw=64,fh=40;
    const size_t n=size_t(w)*h;
    std::vector<uint8_t> fresh(n,100),prev(n,112),rgb(n*3,80);
    std::vector<float> flow(2*fw*fh,.25f);
    auto expected=fresh;
    const auto count=reference_warp(expected,rgb,prev,rgb,w,h,flow,fw,fh,256,160,.6f);
    CHECK(count>0);
    {
        sight::MatteWarpParallelLease held(true);
        CHECK(held.owns());
        std::array<int,4> passed{};
        std::array<std::thread,4> filters;
        for(unsigned i=0;i<filters.size();++i)filters[i]=std::thread([&,i]{
            sight::MatteWarpScratch scratch;
            for(int k=0;k<8;++k){
                auto actual=fresh;
                const auto got=sight::warp_matte(actual,rgb,prev,rgb,w,h,flow,fw,fh,256,160,.6f,scratch);
                if(actual!=expected||got!=count||scratch.last_threads!=1)return;
            }
            passed[i]=1;
        });
        for(auto& f:filters)f.join();
        CHECK(std::all_of(passed.begin(),passed.end(),[](int v){return v==1;}));
    }
    // Exercise eligible parallel execution and repeated retirement while
    // multiple independent workers race to acquire the single helper lease.
    std::array<int,4> passed{};
    std::array<std::thread,4> filters;
    for(unsigned i=0;i<filters.size();++i)filters[i]=std::thread([&,i]{
        for(int k=0;k<16;++k){
            sight::MatteWarpScratch scratch;
            auto actual=fresh;
            const auto got=sight::warp_matte(actual,rgb,prev,rgb,w,h,flow,fw,fh,256,160,.6f,scratch);
            if(actual!=expected||got!=count||scratch.last_threads<1||scratch.last_threads>4)return;
        }
        passed[i]=1;
    });
    for(auto& f:filters)f.join();
    CHECK(std::all_of(passed.begin(),passed.end(),[](int v){return v==1;}));
    auto actual=fresh;
    sight::MatteWarpScratch scratch;
    CHECK(sight::warp_matte(actual,rgb,prev,rgb,w,h,flow,fw,fh,256,160,.6f,scratch)==count);
    CHECK(actual==expected);
    const auto hw=std::thread::hardware_concurrency();
    if(hw>=4)CHECK(scratch.last_threads>1);
    // Aliased history keeps serial read/write ordering.
    auto alias_expected=fresh,alias_actual=fresh;
    const auto alias_count=reference_warp(alias_expected,rgb,alias_expected,rgb,w,h,flow,fw,fh,256,160,.6f);
    CHECK(sight::warp_matte(alias_actual,rgb,alias_actual,rgb,w,h,flow,fw,fh,256,160,.6f,scratch)==alias_count);
    CHECK(alias_actual==alias_expected&&scratch.last_threads==1);
    // Small jobs remain serial even on a large host.
    std::vector<uint8_t> small(16,100),small_prev(16,112),small_rgb(48,80);
    std::vector<float> small_flow(8,.25f);
    CHECK(sight::warp_matte(small,small_rgb,small_prev,small_rgb,4,4,small_flow,2,2,2,2,.6f,scratch)>0);
    CHECK(scratch.last_threads==1);
    std::printf("PARALLEL_WARP_PASS contention=1 retirement=1 alias=1 small_serial=1\n");
    return 0;
}
static void compact_reference(const std::vector<uint8_t>& mask,unsigned w,unsigned h,
                      unsigned sw,unsigned sh,std::vector<uint8_t>& dst){
    if(w==sw&&h==sh){dst.clear();return;}
    dst.resize(size_t(sw)*sh);
    for(unsigned y=0;y<sh;++y)for(unsigned x=0;x<sw;++x){
        const float fy=sh>1?float(y)*float(h-1)/float(sh-1):float(h-1)*.5f;
        const float fx=sw>1?float(x)*float(w-1)/float(sw-1):float(w-1)*.5f;
        const auto y0=std::min(unsigned(fy),h-1),y1=std::min(y0+1,h-1);
        const auto x0=std::min(unsigned(fx),w-1),x1=std::min(x0+1,w-1);
        const float dy=fy-y0,dx=fx-x0;
        const float top=mask[size_t(y0)*w+x0]*(1-dx)+mask[size_t(y0)*w+x1]*dx;
        const float bot=mask[size_t(y1)*w+x0]*(1-dx)+mask[size_t(y1)*w+x1]*dx;
        dst[size_t(y)*sw+x]=uint8_t(std::clamp(std::lround(top*(1-dy)+bot*dy),0L,255L));
    }
}
static int compact_parity(){
    sight::CompactMatteSampler sampler;
    std::vector<uint8_t> mask,actual,expected;
    std::mt19937 rng(72);
    unsigned cases=0;
    for(auto dims:{std::array<unsigned,4>{1280,768,320,192},{640,400,320,200},
        {512,288,320,180},{1279,767,320,191},{320,320,320,320},{5,7,1,3},
        {7,5,3,1},{7,5,1,1},{1,1023,1,320},{1023,1,320,1},{1280,768,320,192}}){
        const auto [w,h,sw,sh]=dims;
        mask.resize(size_t(w)*h);
        for(unsigned pattern=0;pattern<3;++pattern){
            for(size_t i=0;i<mask.size();++i)mask[i]=pattern==0?uint8_t(rng()):pattern==1?uint8_t(i%256):uint8_t(255*(i%2));
            compact_reference(mask,w,h,sw,sh,expected);
            sampler.prepare(mask,w,h,sw,sh,actual);
            CHECK(actual==expected);
            ++cases;
        }
        const auto builds=sampler.axis_rebuilds();
        for(int i=0;i<5;++i)sampler.prepare(mask,w,h,sw,sh,actual);
        CHECK(sampler.axis_rebuilds()==builds);
    }
    puts("COMPACT_PARITY cases=33 axis_reuse=1");
    return 0;
}
int main(int argc,char**){
    CHECK(compact_parity()==0);
    CHECK(parallel_warp_test()==0);
    // Flow graph expects previous RGB planes followed by current planes.
    // A stationary frame must advance history too; a reset must invalidate it.
    {
    sight::LongpipeCanvasPair pair;
    const std::vector<float> a{1,2,3},b{4,5,6},c{7,8,9};
    CHECK(!pair.has_previous(3));
    pair.remember(a);
    CHECK(pair.has_previous(3));
    auto& ab=pair.prepare(b);
    CHECK(ab==std::vector<float>({1,2,3,4,5,6}));
    auto* storage=ab.data();
    pair.remember(b);
    CHECK(pair.prepare(c)==std::vector<float>({4,5,6,7,8,9}));
    CHECK(pair.prepare(c).data()==storage);
    pair.reset();
    CHECK(!pair.has_previous(3));
    pair.remember(std::vector<float>{10,11});
    CHECK(!pair.has_previous(3)&&pair.has_previous(2));
    CHECK(pair.prepare(std::vector<float>{12,13})==std::vector<float>({10,11,12,13}));
    }
    CHECK(warp_parity(argc>1)==0);
    constexpr unsigned w=8,h=4;
    std::vector<uint8_t> prev(w*h,0),cur(w*h,0),prgb(w*h*3,0),rgb=prgb;
    for(unsigned y=0;y<h;++y)for(unsigned x=2;x<4;++x){
        prev[y*w+x]=200;cur[y*w+x+2]=160;
        for(unsigned c=0;c<3;++c){prgb[(y*w+x)*3+c]=180;rgb[(y*w+x+2)*3+c]=180;}
    }
    std::vector<float> flow(8,0);
    std::fill_n(flow.begin(),4,-1.f); // backward dx=-1 base pixel = -2 source pixels
    auto result=cur;
    CHECK(sight::warp_matte(result,rgb,prev,prgb,w,h,flow,2,2,4,2,.75f)>0);
    CHECK(result[4]>cur[4]&&result[4]<=200&&result[2]==0&&result[0]==0);
    auto scene=rgb;std::fill(scene.begin(),scene.end(),255);
    result=cur;CHECK(sight::warp_matte(result,scene,prev,prgb,w,h,flow,2,2,4,2,.75f)==0&&result==cur);
    result=cur;flow[0]=std::numeric_limits<float>::quiet_NaN();
    CHECK(sight::warp_matte(result,rgb,prev,prgb,w,h,flow,2,2,4,2,.75f)==0&&result==cur);
    flow.assign(8,0);std::fill_n(flow.begin(),4,100.f);
    CHECK(sight::warp_matte(result,rgb,prev,prgb,w,h,flow,2,2,4,2,.75f)==0&&result==cur);
    CHECK(sight::warp_matte(result,rgb,prev,prgb,w,h,flow,2,2,4,2,0)==0&&result==cur);
    // A uniform lighting adjustment should not trigger an unnecessary
    // motion warp; translated texture should.
    constexpr unsigned W=96,H=64;
    std::vector<uint8_t> a(W*H*3),lit(a.size()),shifted(a.size());
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x)for(unsigned c=0;c<3;++c){
        const auto i=(size_t(y)*W+x)*3+c;
        a[i]=uint8_t(30+(x*13+y*17+c*29)%170);
        lit[i]=uint8_t(std::lround(a[i]*1.06f+3));
    }
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x)for(unsigned c=0;c<3;++c)
        shifted[(size_t(y)*W+x)*3+c]=a[(size_t(y)*W+(x+W-2)%W)*3+c];
    CHECK(sight::flow_stationary(a,lit,W,H));
    CHECK(sight::flow_stationary(a,a,W,H));
    CHECK(!sight::flow_stationary(a,shifted,W,H));
    CHECK(!sight::flow_stationary(a,lit,0,H));
    CHECK(!sight::flow_stationary(a,std::vector<uint8_t>{},W,H));
    puts("SIGHT_FLOW_MATTE_UNIT_PASS");
}
