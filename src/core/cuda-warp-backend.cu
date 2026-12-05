#include "cuda-warp-abi.h"
#include "flow-matte.hpp"
#include <memory>
#include <cstring>
#include <new>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
namespace sight {
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
 T* p=nullptr;size_t capacity=0;
 ~Buffer(){if(p)cudaFree(p);}
 void reserve(size_t n){if(n<=capacity)return;if(p){check(cudaFree(p));p=nullptr;capacity=0;}check(cudaMalloc((void**)&p,n*sizeof(T)));capacity=n;}
 size_t growth_bytes(size_t n) const noexcept{return n>capacity?n*sizeof(T):0;}
 void upload(const T* src,size_t n,cudaStream_t s){reserve(n);check(cudaMemcpyAsync(p,src,n*sizeof(T),cudaMemcpyHostToDevice,s));}
};
// At most two contexts retain device allocations at once. The geometric
// limits below bound each context to less than 16 MiB of device buffers
// (excluding CUDA runtime/context overhead).
class WarpSlot {
 static inline std::atomic<unsigned> used{0};
 bool owns_=false;
public:
 WarpSlot(){
   auto n=used.load(std::memory_order_relaxed);
   while(n<2){if(used.compare_exchange_weak(n,n+1,std::memory_order_acq_rel)){owns_=true;break;}}
 }
 ~WarpSlot(){if(owns_)used.fetch_sub(1,std::memory_order_release);}
 bool owns()const{return owns_;}
};
struct DeviceState{
 WarpSlot slot;
 int device=-1;
 cudaStream_t stream=nullptr;
 Buffer<uint8_t> fresh,prev,rgb,prgb,out;
 Buffer<float> flow,gate;
 Buffer<MatteSampleAxis> xs,ys;
 Buffer<unsigned> counts;
 std::vector<uint8_t> host_out;
 std::vector<unsigned> host_counts;
 // Charge complete replacement buffers, not just their capacity delta.
 // The old allocation may still be resident when admission is evaluated.
 size_t growth_bytes(size_t n,size_t fn,unsigned w,unsigned h,unsigned blocks)const noexcept{
   return fresh.growth_bytes(n)+prev.growth_bytes(n)+rgb.growth_bytes(3*n)
       +prgb.growth_bytes(3*n)+out.growth_bytes(n)+flow.growth_bytes(2*fn)
       +gate.growth_bytes(fn)+xs.growth_bytes(w)+ys.growth_bytes(h)
       +counts.growth_bytes(blocks);
 }
 DeviceState(){if(slot.owns()){check(cudaGetDevice(&device));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}}
 ~DeviceState(){if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
};
// Advisory headroom, not a reservation across processes/plugins. Read the
// device budget only when buffers grow, never on steady-state frames.
static size_t reserve_bytes() noexcept {
 constexpr size_t mib=1024*1024, floor=256*mib;
 const char* value=std::getenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB");
 if(!value||!*value)return floor;
 size_t count=0;
 constexpr size_t limit=std::numeric_limits<size_t>::max()/mib;
 for(const char* p=value;*p;++p){
   if(*p<'0'||*p>'9')return floor;
   const size_t digit=static_cast<size_t>(*p-'0');
   if(count>(limit-digit)/10)return std::numeric_limits<size_t>::max();
   count=count*10+digit;
 }
 return std::max(floor,count*mib);
}
static bool admit_growth(size_t bytes){
 if(!bytes)return true;
 size_t free=0,total=0;
 check(cudaMemGetInfo(&free,&total));
 const size_t reserve=reserve_bytes();
 return free>=reserve&&bytes<=free-reserve;
}
struct Context {
 std::unique_ptr<DeviceState> state;
 MatteWarpScratch scratch;
 ~Context(){retire();}
 void retire() noexcept {
   int prior=-1;
   bool restore=false;
   if(state&&state->device>=0&&cudaGetDevice(&prior)==cudaSuccess&&prior!=state->device)
      restore=cudaSetDevice(state->device)==cudaSuccess;
   state.reset();
   if(restore)cudaSetDevice(prior);
 }
};
struct Sample{
 unsigned a,b,c,d;float dx,dy;
 __device__ Sample(unsigned w,MatteSampleAxis x,MatteSampleAxis y):a(y.lo*w+x.lo),b(y.lo*w+x.hi),c(y.hi*w+x.lo),d(y.hi*w+x.hi),dx(x.weight),dy(y.weight){}
 template<unsigned Stride=1,class T> __device__ float read(const T* p,unsigned ch=0)const{
  return (float(p[a*Stride+ch])*(1-dx)+float(p[b*Stride+ch])*dx)*(1-dy)
      +(float(p[c*Stride+ch])*(1-dx)+float(p[d*Stride+ch])*dx)*dy;
 }
};
__device__ MatteSampleAxis axis(float v,unsigned extent){
 v=fminf(fmaxf(v,0.f),float(extent-1));unsigned lo=unsigned(v);return {lo,min(lo+1,extent-1),v-lo};
}
__device__ uint8_t pixel(unsigned i,unsigned w,unsigned h,unsigned fw,unsigned fh,float sx,float sy,float retention,
 const uint8_t* fresh,const uint8_t* rgb,const uint8_t* prev,const uint8_t* prgb,const float* flow,const float* gate,
 const MatteSampleAxis* xs,const MatteSampleAxis* ys){
 unsigned x=i%w,y=i/w;
 uint8_t a=fresh[i];Sample grid(fw,xs[x],ys[y]);float weight=retention*grid.read(gate);
 if(!(weight>0))return a;
 float px=x+sx*grid.read(flow),py=y+sy*grid.read(flow+fw*fh);
 if(!(px>=0&&py>=0&&px<=w-1&&py<=h-1))return a;
 Sample sample(w,axis(px,w),axis(py,h));float old=sample.read(prev);
 if(fabsf(old-a)>64)return a;
 uint8_t v=uint8_t(min(max(int(roundf(a*(1-weight)+old*weight)),0),255));
 if(v==a)return a;
 float delta=0;for(unsigned c=0;c<3;++c)delta=fmaxf(delta,fabsf(rgb[3*i+c]-sample.read<3>(prgb,c)));
 return delta>24?a:v;
}
__global__ void kernel(unsigned w,unsigned h,unsigned fw,unsigned fh,float sx,float sy,float retention,
 const uint8_t* fresh,const uint8_t* rgb,const uint8_t* prev,const uint8_t* prgb,const float* flow,const float* gate,
 const MatteSampleAxis* xs,const MatteSampleAxis* ys,uint8_t* out,unsigned* counts){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
 bool changed=false;
 if(i<w*h){uint8_t v=pixel(i,w,h,fw,fh,sx,sy,retention,fresh,rgb,prev,prgb,flow,gate,xs,ys);out[i]=v;changed=v!=fresh[i];}
 __shared__ unsigned warp_counts[8];
 unsigned bits=__ballot_sync(0xffffffff,changed);
 if(threadIdx.x%32==0)warp_counts[threadIdx.x/32]=__popc(bits);
 __syncthreads();
 if(threadIdx.x==0){unsigned sum=0;for(unsigned k=0;k<8;++k)sum+=warp_counts[k];counts[blockIdx.x]=sum;}
}
static int apply(void* opaque,const sight_cuda_warp_frame_v1* frame,size_t* changed) noexcept{
 if(!opaque||!frame||!changed)return 0;
 auto& context=*static_cast<Context*>(opaque);
 auto& scratch=context.scratch;
 const auto& f=*frame;
 auto* alpha=f.alpha;auto* rgb=f.rgb;auto* prev=f.prev;auto* prgb=f.prgb;
 auto* flow=f.flow;
 const unsigned w=f.w,h=f.h,fw=f.fw,fh=f.fh,bw=f.bw,bh=f.bh;
 float retention=f.retention;
 const size_t n=size_t(w)*h,fn=size_t(fw)*fh;
 if(!w||!h||!fw||!fh||!bw||!bh||w>1280||h>1280||fw>320||fh>320||
 !(retention>0)||!alpha||!prev||!rgb||!prgb||!flow||alpha==prev||
 f.alpha_len!=n||f.prev_len!=n||f.rgb_len!=3*n||f.prgb_len!=3*n||f.flow_len!=2*fn||
 !std::all_of(flow,flow+2*fn,[](float v){return std::isfinite(v);}))return 0;
 try{
 std::unique_ptr<DeviceState> candidate;
 if(!context.state){
     candidate=std::make_unique<DeviceState>();
     if(!candidate->slot.owns())return 0;
 }
 auto& device=context.state?*context.state:*candidate;
 int current=-1;check(cudaGetDevice(&current));
 if(current!=device.device)throw std::runtime_error("CUDA device changed");
 const unsigned blocks=unsigned((n+255)/256);
 if(!admit_growth(device.growth_bytes(n,fn,w,h,blocks)))return 0;
 if(candidate)context.state=std::move(candidate);
 retention=std::min(retention,.9f);scratch.prepare(w,h,fw,fh);
 const auto*dx=flow;const auto*dy=dx+fn;
 for(unsigned y=0;y<fh;++y)for(unsigned x=0;x<fw;++x){
    const size_t i=size_t(y)*fw+x;
    unsigned l=x?x-1:x,r=std::min(x+1,fw-1),u=y?y-1:y,d=std::min(y+1,fh-1);
    const float divx=r==l?0:(dx[size_t(y)*fw+r]-dx[size_t(y)*fw+l])*float(fw)/bw/(r-l);
    const float divy=d==u?0:(dy[size_t(d)*fw+x]-dy[size_t(u)*fw+x])*float(fh)/bh/(d-u);
    const float magnitude=std::hypot(dx[i],dy[i]);const float divergence=std::abs(divx)+std::abs(divy);
    scratch.gate[i]=std::max(0.f,1-magnitude/12)*std::max(0.f,1-divergence);
 }
 auto s=device.stream;
 device.fresh.upload(alpha,n,s);device.rgb.upload(rgb,3*n,s);
 device.prev.upload(prev,n,s);device.prgb.upload(prgb,3*n,s);
 device.flow.upload(flow,2*fn,s);device.gate.upload(scratch.gate.data(),fn,s);
 device.xs.upload(scratch.xs.data(),w,s);device.ys.upload(scratch.ys.data(),h,s);
 device.out.reserve(n);device.counts.reserve(blocks);
 kernel<<<blocks,256,0,s>>>(w,h,fw,fh,float(w)/bw,float(h)/bh,retention,device.fresh.p,device.rgb.p,
 device.prev.p,device.prgb.p,device.flow.p,device.gate.p,device.xs.p,device.ys.p,device.out.p,device.counts.p);
 check(cudaGetLastError());
 device.host_out.resize(n);device.host_counts.resize(blocks);
 check(cudaMemcpyAsync(device.host_out.data(),device.out.p,n,cudaMemcpyDeviceToHost,s));
 check(cudaMemcpyAsync(device.host_counts.data(),device.counts.p,blocks*sizeof(unsigned),cudaMemcpyDeviceToHost,s));
 check(cudaStreamSynchronize(s));
 size_t count=0;for(auto v:device.host_counts)count+=v;
 std::memcpy(alpha,device.host_out.data(),n);
 *changed=count;return 1;
 }catch(...){
     context.retire();
     return -1;
 }
}
static void* create() noexcept{return new(std::nothrow) Context;}
static void destroy(void* context) noexcept{delete static_cast<Context*>(context);}
}
extern "C" __attribute__((visibility("default")))
const sight_cuda_warp_api_v1* sight_cuda_warp_get_api_v1() noexcept{
 static const sight_cuda_warp_api_v1 api{1,sizeof(sight_cuda_warp_api_v1),
    sight::create,sight::destroy,sight::apply};
 return &api;
}
