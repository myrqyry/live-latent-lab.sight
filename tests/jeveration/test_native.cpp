#include "engines/jeveration_native.hpp"
#include "engines/jeveration_prompt.hpp"
#include "common/gpu-init-admission.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <atomic>
using namespace lll::engines::jeveration;
static void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
template<class T> static std::vector<T> read(std::istream& f,size_t n){
 std::vector<T> v(n);require(bool(f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T))),"short fixture");return v;
}
int main(int argc,char** argv){
 try {
  Inputs bad;
  require(!validate(bad),"empty input accepted");
  Inputs in;in.prompt_ids={1};in.state.resize(128*64);in.t=.5f;in.noise.resize(128*8192);in.clip_ids.resize(77);
  require(validate(in),"valid shaped input rejected");
  in.noise[0]=std::numeric_limits<float>::infinity();require(!validate(in),"infinite noise accepted");in.noise[0]=0;
  in.t=-1;require(!validate(in),"invalid time accepted");in.t=.5f;
  in.prompt_ids[0]=-1;require(!validate(in),"negative ID accepted");
  in.prompt_ids[0]=248070;require(!validate(in),"out-of-vocabulary Qwen ID accepted");
  in.prompt_ids[0]=1;in.clip_ids[0]=49408;require(!validate(in),"out-of-vocabulary CLIP ID accepted");
  NativeEngine engine;
  require(!engine.initialize("/nonexistent-jeveration"),"missing model accepted");
  if(argc==1){std::cout<<"Contract checks passed\n";return 0;}
  require(argc==4,"model fixture and reference RGB required");
  std::ifstream f(argv[2],std::ios::binary);
  auto n=read<uint32_t>(f,1)[0];require(n>0&&n<=512,"bad fixture length");
  in.prompt_ids=read<int64_t>(f,n);in.state=read<float>(f,128*64);in.t=read<float>(f,1)[0];in.noise=read<float>(f,128*8192);in.clip_ids=read<int64_t>(f,77);
  require(!engine.initialize(argv[1],[]{return true;}),"pre-cancelled initialization succeeded");
  require(engine.initialize(argv[1]),engine.last_error().c_str());
  { lll_gpu_init::Lease shared;require(shared.try_acquire()==lll_gpu_init::Admission::acquired,"shared fixture lock unavailable");
    require(engine.generate(in).status==Status::busy,"ignored shared GPU initialization lease"); }
  auto prepared=prepare_verified_prompt(argv[1],"a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration",42);
  require(prepared.prompt_ids==in.prompt_ids,"Qwen token parity failed");
  require(prepared.clip_ids==in.clip_ids,"CLIP token parity failed");
  require(prepared.t==in.t,"time parity failed");
  for(size_t i=0;i<in.state.size();i++)require(std::abs(prepared.state[i]-in.state[i])<=1e-6f,"state parity failed");
  for(size_t i=0;i<in.noise.size();i++)require(std::abs(prepared.noise[i]-in.noise[i])<=1e-6f,"noise parity failed");
  // Reference IDs from the pinned JS Tokenizers 0.2.0 package.
  auto parity=[&](const std::string& text,std::vector<int64_t> q,std::vector<int64_t> c){
    auto got=prepare_verified_prompt(argv[1],text,42);
    require(got.prompt_ids.size()==q.size()+17,"Qwen template length mismatch");
    require(std::equal(q.begin(),q.end(),got.prompt_ids.begin()+8),"Qwen prompt parity mismatch");
    c.resize(77);
    require(got.clip_ids==c,"CLIP prompt parity mismatch");
  };
  parity("  Café\t猫 — 🌙!\n",{220,63457,197,98500,1892,10838,234,247,0,198},{49406,15304,163,234,360,2005,42330,256,49407});
  parity("I can't believe it! 12345",{40,628,914,4267,424,0,220,16,17,18,19,20},{49406,328,753,713,2649,585,256,272,273,274,275,276,49407});
  parity("ΕΛΛΆΔΑ ΣΟΣ",{168953,169042,169042,169347,168977,153061,150106,228790},{49406,138,113,138,119,138,119,138,105,138,112,138,365,139,225,138,123,139,480,49407});
  std::string long_prompt;for(int i=0;i<160;i++)long_prompt+="a ";
  std::vector<int64_t> q(128,264),c(77,320);q[0]=64;c[0]=49406;c[76]=49407;
  parity(long_prompt,q,c);
  parity("a purple octopus playing a tiny piano on the moon, whimsical illustration",{64,24142,17940,44341,5442,264,13280,25439,383,279,17257,11,66765,908,37741},{49406,320,5496,22327,1629,320,5591,7894,525,518,3293,267,42282,6052,49407});
  auto zero=prepare_verified_prompt(argv[1],"cabin",0),one=prepare_verified_prompt(argv[1],"cabin",1);
  require(zero.state==one.state&&zero.noise==one.noise&&zero.t==one.t,"upstream seed alias mismatch");
  require(zero.noise!=prepared.noise,"changed seed did not change noise");
  bool invalid=false;try{prepare_verified_prompt(argv[1],std::string(1,char(0xff)),42);}catch(const std::exception&){invalid=true;}
  require(invalid,"invalid UTF-8 accepted");
  NativeEngine other;require(other.initialize(argv[1]),"second engine initialization failed");
  std::atomic<bool> cancelled{false};int runs=0;
  // Real CUDA run, request cancellation after the first completed graph.
  auto aborted=engine.generate(in,[&]{return cancelled.load();},[&](int done,int total){require(total==13,"wrong total");runs=done;
    std::thread concurrent([&]{require(engine.generate(in).status==Status::busy,"same engine did not reject concurrency");require(other.generate(in).status==Status::busy,"second engine did not reject concurrency");});concurrent.join();
    cancelled=true;});
  require(aborted.status==Status::cancelled&&aborted.rgb.empty()&&runs==1,"cancelled job published or continued");
  cancelled=false;
  auto result=engine.generate_prompt("a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration",42,[&]{return cancelled.load();});
  require(result.status==Status::success,"native image failed");
  std::ifstream ref(argv[3],std::ios::binary);
  auto expected=read<uint8_t>(ref,512*512*3);
  require(result.rgb==expected,"native reference mismatch");
  require(result.codes.size()==128,"bad code count");
  // Cancellation before acquisition must not execute a graph.
  cancelled=true;runs=0;
  auto before=engine.generate(in,[&]{return cancelled.load();},[&](int,int){++runs;});
  require(before.status==Status::cancelled&&runs==0&&before.rgb.empty(),"pre-cancel failed");
  engine.shutdown();
  require(engine.generate(in).status==Status::error,"shutdown left engine ready");
  std::cout<<"Real native cancellation/recovery/reference passed\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
