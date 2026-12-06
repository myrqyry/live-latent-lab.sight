#include "cuda-warp-abi.h"
#include "flow-matte.hpp"
#include "cuda-warp-layout.hpp"
#include "../common/gpu-init-admission.hpp"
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
 void upload(const T* src,size_t n,cudaStream_t s){check(cudaMemcpyAsync(p,src,n*sizeof(T),cudaMemcpyHostToDevice,s));}
};
// Reusable pinned staging makes the two bulk DMA operations genuinely
// asynchronous on the worker's nonblocking stream. If the host refuses
// page locking, keep the same layout with pageable memory.
struct HostArena {
 uint8_t* pinned=nullptr;size_t capacity=0;
 std::vector<uint8_t> pageable;
 ~HostArena(){if(pinned)cudaFreeHost(pinned);}
 uint8_t* data(){return pinned?pinned:pageable.data();}
 void reserve(size_t n){
   if(n<=capacity)return;
   if(pinned){check(cudaFreeHost(pinned));pinned=nullptr;capacity=0;}
   const auto err=cudaMallocHost(reinterpret_cast<void**>(&pinned),n);
   if(err==cudaErrorMemoryAllocation){cudaGetLastError();pinned=nullptr;pageable.resize(n);}
   else {check(err);std::vector<uint8_t>().swap(pageable);}
   capacity=n;std::memset(data(),0,n);
 }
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
 Buffer<uint8_t> input,output;
 HostArena host_input,host_output;
 std::vector<uint8_t> direct_out;
 std::vector<unsigned> direct_counts;
 cudaGraphExec_t graph=nullptr;
 std::array<unsigned,6> graph_geometry{};
 float graph_retention=0;
 bool graph_unavailable=false;
 void clear_graph() noexcept {
   if(graph){cudaGraphExecDestroy(graph);graph=nullptr;}
 }
 // Charge complete device replacement arenas, not just capacity deltas.
 // Host staging is not device VRAM and does not hold the device growth lease.
 size_t growth_bytes(const WarpLayout&l)const noexcept{
   return input.growth_bytes(l.input_bytes)+output.growth_bytes(l.output_bytes);
 }
 void reserve_frame(const WarpLayout&l){
   // Captured device addresses must never outlive their allocations.
   clear_graph();
   input.reserve(l.input_bytes);output.reserve(l.output_bytes);
 }
 DeviceState(){if(slot.owns()){check(cudaGetDevice(&device));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));}}
 ~DeviceState(){if(stream){cudaStreamSynchronize(stream);clear_graph();cudaStreamDestroy(stream);}}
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
 const bool graph_requested=[]{
   const char* v=std::getenv("SIGHT_LONGPIPE_CUDA_WARP_GRAPH");
   return v&&std::strcmp(v,"1")==0;
 }();
 uint64_t graph_builds=0,graph_replays=0;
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
// Explicit nodes avoid capturing unrelated runtime activity on this
// worker. Only pinned, stable host addresses are eligible.
static bool prepare_graph(Context& context,DeviceState& d,const WarpLayout& l,
 unsigned w,unsigned h,unsigned fw,unsigned fh,unsigned bw,unsigned bh,float retention,unsigned blocks){
#if CUDART_VERSION >= 11040
 const std::array<unsigned,6> geometry{w,h,fw,fh,bw,bh};
 if(d.graph&&d.graph_geometry==geometry&&d.graph_retention==retention)return true;
 d.clear_graph();
 // Pageable staging can become pinned after a later successful growth;
 // do not permanently disable graph creation merely because pinning failed.
 if(!context.graph_requested||d.graph_unavailable||!d.host_input.pinned||!d.host_output.pinned)return false;
 // Graph instantiation may allocate driver resources. Do not make a
 // competing initializer wait for this optional optimization.
 lll_gpu_init::Lease admission;
 if(admission.try_acquire()!=lll_gpu_init::Admission::acquired)return false;
 cudaGraph_t graph=nullptr;
 cudaGraphNode_t upload=nullptr,compute=nullptr,download=nullptr;
 auto* in=d.input.p;auto* out=d.output.p;
 const uint8_t *fresh=in+l.fresh,*rgb=in+l.rgb,*prev=in+l.prev,*prgb=in+l.prgb;
 const float *flow=reinterpret_cast<const float*>(in+l.flow),*gate=reinterpret_cast<const float*>(in+l.gate);
 const auto* xs=reinterpret_cast<const MatteSampleAxis*>(in+l.xs);
 const auto* ys=reinterpret_cast<const MatteSampleAxis*>(in+l.ys);
 auto* alpha=out+l.out;auto* counts=reinterpret_cast<unsigned*>(out+l.counts);
 float sx=float(w)/bw,sy=float(h)/bh;
 void* args[]={&w,&h,&fw,&fh,&sx,&sy,&retention,&fresh,&rgb,&prev,&prgb,&flow,&gate,&xs,&ys,&alpha,&counts};
 cudaKernelNodeParams params{};
 params.func=reinterpret_cast<void*>(kernel);params.gridDim=dim3(blocks);params.blockDim=dim3(256);
 params.kernelParams=args;
 auto status=cudaGraphCreate(&graph,0);
 if(status==cudaSuccess)status=cudaGraphAddMemcpyNode1D(&upload,graph,nullptr,0,in,d.host_input.data(),l.input_bytes,cudaMemcpyHostToDevice);
 if(status==cudaSuccess)status=cudaGraphAddKernelNode(&compute,graph,&upload,1,&params);
 if(status==cudaSuccess)status=cudaGraphAddMemcpyNode1D(&download,graph,&compute,1,d.host_output.data(),out,l.output_bytes,cudaMemcpyDeviceToHost);
 if(status==cudaSuccess)status=cudaGraphInstantiateWithFlags(&d.graph,graph,0);
 if(graph)cudaGraphDestroy(graph);
 if(status!=cudaSuccess){
   // No graph work was submitted. Keep the ordinary checked stream
   // path available and avoid repeated unsupported/failed instantiation.
   d.clear_graph();d.graph_unavailable=true;cudaGetLastError();return false;
 }
 d.graph_geometry=geometry;d.graph_retention=retention;++context.graph_builds;
 return true;
#else
 (void)context;(void)d;(void)l;(void)w;(void)h;(void)fw;(void)fh;(void)bw;(void)bh;(void)retention;(void)blocks;
 return false;
#endif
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
 const unsigned blocks=unsigned((n+255)/256);
 const WarpLayout layout(w,h,fw,fh);
 // Serialize cold stream creation and check+allocation with other LLL
 // GPU initializers. Reuse never touches the shared filesystem lease.
 const bool growing=!context.state||context.state->growth_bytes(layout)!=0;
 lll_gpu_init::Lease admission;
 if(growing&&admission.try_acquire()!=lll_gpu_init::Admission::acquired)return 0;
 std::unique_ptr<DeviceState> candidate;
 if(!context.state){
     candidate=std::make_unique<DeviceState>();
     if(!candidate->slot.owns())return 0;
 }
 auto& device=context.state?*context.state:*candidate;
 int current=-1;check(cudaGetDevice(&current));
 if(current!=device.device)throw std::runtime_error("CUDA device changed");
 if(growing){
     if(!admit_growth(device.growth_bytes(layout)))return 0;
     device.reserve_frame(layout);
 }
 if(candidate)context.state=std::move(candidate);
 admission.release(); // No shared lock during CPU prep, copies, kernel or sync.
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
 auto* in=device.input.p;auto* out=device.output.p;
 // At larger sizes, extra CPU staging copies outweigh the savings.
 // The cutoff is based on the qualified 384/640/1280 benchmark tiers.
 const bool packed=n<=256000;
 bool graph_replay=false;
 if(packed){
   if(!growing&&(layout.input_bytes>device.host_input.capacity||layout.output_bytes>device.host_output.capacity))
     device.clear_graph(); // pinned host addresses are captured too
   device.host_input.reserve(layout.input_bytes);device.host_output.reserve(layout.output_bytes);
   auto* host=device.host_input.data();
   std::memcpy(host+layout.fresh,alpha,n);
   std::memcpy(host+layout.rgb,rgb,3*n);
   std::memcpy(host+layout.prev,prev,n);
   std::memcpy(host+layout.prgb,prgb,3*n);
   std::memcpy(host+layout.flow,flow,2*fn*sizeof(float));
   std::memcpy(host+layout.gate,scratch.gate.data(),fn*sizeof(float));
   std::memcpy(host+layout.xs,scratch.xs.data(),w*sizeof(MatteSampleAxis));
   std::memcpy(host+layout.ys,scratch.ys.data(),h*sizeof(MatteSampleAxis));
   graph_replay=context.graph_requested&&prepare_graph(context,device,layout,w,h,fw,fh,bw,bh,retention,blocks);
   if(graph_replay)check(cudaGraphLaunch(device.graph,s));
   else device.input.upload(host,layout.input_bytes,s);
 }else{
   device.clear_graph();
   auto upload=[&](size_t offset,const void* p,size_t bytes){
     check(cudaMemcpyAsync(in+offset,p,bytes,cudaMemcpyHostToDevice,s));
   };
   upload(layout.fresh,alpha,n);upload(layout.rgb,rgb,3*n);
   upload(layout.prev,prev,n);upload(layout.prgb,prgb,3*n);
   upload(layout.flow,flow,2*fn*sizeof(float));upload(layout.gate,scratch.gate.data(),fn*sizeof(float));
   upload(layout.xs,scratch.xs.data(),w*sizeof(MatteSampleAxis));
   upload(layout.ys,scratch.ys.data(),h*sizeof(MatteSampleAxis));
 }
 if(!graph_replay){
   kernel<<<blocks,256,0,s>>>(w,h,fw,fh,float(w)/bw,float(h)/bh,retention,in+layout.fresh,in+layout.rgb,
   in+layout.prev,in+layout.prgb,reinterpret_cast<const float*>(in+layout.flow),reinterpret_cast<const float*>(in+layout.gate),
   reinterpret_cast<const MatteSampleAxis*>(in+layout.xs),reinterpret_cast<const MatteSampleAxis*>(in+layout.ys),
   out+layout.out,reinterpret_cast<unsigned*>(out+layout.counts));
   check(cudaGetLastError());
 }
 size_t count=0;
 if(packed){
   auto* result=device.host_output.data();
   if(!graph_replay)check(cudaMemcpyAsync(result,out,layout.output_bytes,cudaMemcpyDeviceToHost,s));
   check(cudaStreamSynchronize(s));
   if(graph_replay)++context.graph_replays;
   for(unsigned k=0;k<blocks;++k){unsigned v;std::memcpy(&v,result+layout.counts+k*sizeof(v),sizeof(v));count+=v;}
   std::memcpy(alpha,result+layout.out,n);
 }else{
   // resize only grows capacity when required; keep storage across frames.
   if(device.direct_out.size()<n)device.direct_out.resize(n);
   if(device.direct_counts.size()<blocks)device.direct_counts.resize(blocks);
   check(cudaMemcpyAsync(device.direct_out.data(),out+layout.out,n,cudaMemcpyDeviceToHost,s));
   check(cudaMemcpyAsync(device.direct_counts.data(),out+layout.counts,blocks*sizeof(unsigned),cudaMemcpyDeviceToHost,s));
   check(cudaStreamSynchronize(s));
   for(unsigned k=0;k<blocks;++k)count+=device.direct_counts[k];
   std::memcpy(alpha,device.direct_out.data(),n);
 }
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

// Optional diagnostic symbol; the existing v1 apply ABI remains unchanged.
extern "C" __attribute__((visibility("default")))
void sight_cuda_warp_graph_stats_v1(void* opaque,uint64_t* builds,uint64_t* replays) noexcept{
 if(!opaque)return;
 const auto& c=*static_cast<const sight::Context*>(opaque);
 if(builds)*builds=c.graph_builds;
 if(replays)*replays=c.graph_replays;
}
