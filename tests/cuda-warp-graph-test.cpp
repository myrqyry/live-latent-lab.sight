#include "core/cuda-warp-abi.h"
#include "core/flow-matte.hpp"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "common/gpu-init-admission.hpp"
#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);return 1;}}while(false)
int main(int argc,char**argv){
 CHECK(argc==2);CHECK(setenv("SIGHT_LONGPIPE_CUDA_WARP_GRAPH","1",1)==0);
 char directory[]="/tmp/sight-warp-graph.XXXXXX";
 CHECK(mkdtemp(directory));CHECK(setenv("LLL_GPU_INIT_LOCK_DIR",directory,1)==0);
 struct Cleanup{const char*dir;~Cleanup(){unlink((std::string(dir)+"/lll-gpu-init-v1.lock").c_str());rmdir(dir);}} cleanup{directory};
 auto*lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);CHECK(lib);
 auto get=reinterpret_cast<sight_cuda_warp_get_api_v1_fn>(dlsym(lib,"sight_cuda_warp_get_api_v1"));
 using Stats=void(*)(void*,uint64_t*,uint64_t*);
 auto stats=reinterpret_cast<Stats>(dlsym(lib,"sight_cuda_warp_graph_stats_v1"));CHECK(get&&stats);
 auto*api=get();auto*ctx=api->create();CHECK(ctx);
 uint64_t builds=0,replays=0;std::mt19937 rng(83);sight::MatteWarpScratch scratch;
 auto run=[&](unsigned w,unsigned h,unsigned fw,unsigned fh,unsigned bw,unsigned bh,float retention,int expected_rc=1){
   size_t n=size_t(w)*h,fn=size_t(fw)*fh;
   std::vector<uint8_t> a(n),prev(n),rgb(3*n),prgb(3*n);
   std::vector<float> flow(2*fn);
   for(size_t i=0;i<n;++i){prev[i]=uint8_t(rng());a[i]=uint8_t(std::clamp(int(prev[i])+int(rng()%21)-10,0,255));}
   for(size_t i=0;i<3*n;++i){prgb[i]=uint8_t(rng());rgb[i]=uint8_t(std::clamp(int(prgb[i])+int(rng()%21)-10,0,255));}
   for(auto& v:flow)v=float(int(rng()%9)-4)/16.f;
   auto expected=a;const auto ref=sight::warp_matte(expected,rgb,prev,prgb,w,h,flow,fw,fh,bw,bh,retention,scratch);
   sight_cuda_warp_frame_v1 f{a.data(),rgb.data(),prev.data(),prgb.data(),flow.data(),n,3*n,n,3*n,2*fn,w,h,fw,fh,bw,bh,retention};
   size_t changed=999;
   const auto original=a;
   const int rc=api->apply(ctx,&f,&changed);
   const bool ok=rc==expected_rc&&(rc==1?a==expected&&changed==ref:a==original&&changed==999);
   stats(ctx,&builds,&replays);return ok;
 };
 CHECK(run(64,32,8,4,32,16,.6f));CHECK(builds==1&&replays==1);
 CHECK(run(64,32,8,4,32,16,.6f));CHECK(builds==1&&replays==2);
 CHECK(run(64,32,8,4,32,16,.4f));CHECK(builds==2&&replays==3);
 CHECK(run(32,64,4,8,16,32,.4f));CHECK(builds==3&&replays==4);
 CHECK(setenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB","1048576",1)==0);
 CHECK(run(640,400,64,40,256,160,.6f,0));CHECK(builds==3&&replays==4);
 CHECK(run(32,64,4,8,16,32,.4f));CHECK(builds==3&&replays==5);
 CHECK(unsetenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB")==0);
 CHECK(run(640,400,64,40,256,160,.6f));CHECK(builds==4&&replays==6);
 CHECK(run(640,400,64,40,256,160,.6f));CHECK(builds==4&&replays==7);
 CHECK(run(1280,768,80,48,320,192,.6f));CHECK(builds==4&&replays==7);
 CHECK(run(640,400,64,40,256,160,.6f));CHECK(builds==5&&replays==8);
 lll_gpu_init::Lease competitor;
 CHECK(competitor.try_acquire()==lll_gpu_init::Admission::acquired);
 // A matching graph can replay while a competitor holds the lease.
 CHECK(run(640,400,64,40,256,160,.6f));CHECK(builds==5&&replays==9);
 // Changing retention needs a new graph; use the checked ordinary stream
 // instead of failing a valid frame or waiting for initialization.
 CHECK(run(640,400,64,40,256,160,.5f));CHECK(builds==5&&replays==9);
 competitor.release();
 CHECK(run(640,400,64,40,256,160,.5f));CHECK(builds==6&&replays==10);
 api->destroy(ctx);
 CHECK(unsetenv("SIGHT_LONGPIPE_CUDA_WARP_GRAPH")==0);
 ctx=api->create();CHECK(ctx);
 CHECK(run(640,400,64,40,256,160,.6f));CHECK(builds==0&&replays==0);
 api->destroy(ctx);dlclose(lib);
 puts("WARP_GRAPH changing_inputs=1 growth=1 geometry=1 retention=1 default_off=1 PASS");
}
