#include "engines/jeveration_native.hpp"
#include "engines/jeveration_dense.hpp"
#include "engines/jeveration_prompt.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>
using namespace lll::engines::jeveration;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class T>std::vector<T> read(const std::filesystem::path& p,size_t n){
 std::vector<T> v(n);std::ifstream f(p,std::ios::binary);
 require(bool(f.read(reinterpret_cast<char*>(v.data()),n*sizeof(T)))&&f.peek()==-1,"bad fixture");return v;
}
int main(int argc,char**argv){
 try{
  auto p=dense_positions(28);auto l=892;
  require(p.size()==3*l&&p[4]==4&&p[l+29]==5&&p[2*l+29]==5&&p[l-432]==52,"position contract");
  auto raw=assemble_dense(std::vector<float>(432*256,2.f),1,3,7);
  require(raw.size()==21&&std::all_of(raw.begin(),raw.end(),[](float x){return std::abs(x-2)<1e-6;}),"overlap and resize constant");
  auto depth=convert_dense(DenseTask::depth,raw,3,7);
  require(depth.size()==21&&std::abs(depth[0]-std::exp(2.f))<1e-5,"depth transform");
  bool bad=false;try{dense_positions(161);}catch(...){bad=true;}require(bad,"sequence overflow accepted");
  bad=false;try{assemble_dense({},1,3,7);}catch(...){bad=true;}require(bad,"invalid windows accepted");
  if(argc==1)return 0;
  require(argc==2,"cache root expected");
  std::filesystem::path root=argv[1],work=root/"dense-probe.4TDbtF",model=root/"687b4fe9993ade3525b54056708406152333bd27";
  DenseRequest req{{work/"backbone",root/"vision-probe.A6qY1H",work/"official-heads"},read<uint8_t>(work/"room.rgb",384*288*3),384,288,DenseTask::seg};
  auto patches=dense_patchify(req.rgb,req.width,req.height);
  require(patches==read<float>(work/"room-patches.bin",1728*1536),"actual image preprocessing differs");
  NativeEngine e;require(e.initialize(model),"initialization failed");
  auto badreq=req;badreq.rgb.pop_back();require(e.predict_dense(badreq).status==Status::error,"invalid source accepted");
  bool cancel=false;auto aborted=e.predict_dense(req,[&]{return cancel;},[&](int n,int total){require(n==1&&total==12,"bad progress");cancel=true;});
  std::cout<<"DENSE_CANCEL status="<<int(aborted.status)<<" error="<<aborted.error<<std::endl;
  require(aborted.status==Status::cancelled&&aborted.values.empty(),"cancelled output published");
  for(auto [task,name,channels]:{std::tuple{DenseTask::seg,"seg",1},std::tuple{DenseTask::depth,"depth",1},std::tuple{DenseTask::normal,"normal",3}}){
   req.task=task;
   auto ids=prepare_verified_dense(model,task);
   require(ids==read<int64_t>(work/(std::string(name)+"-ids.bin"),ids.size()),"tokenizer parity");
   int stages=0;auto result=e.predict_dense(req,{},[&](int n,int total){require(total==12,"wrong stage total");stages=n;});
   if(result.status!=Status::success)throw std::runtime_error(result.error);
   auto ref=read<float>(work/(std::string(name)+"-reference.f32"),384*288*channels);
   require(result.width==384&&result.height==288&&result.channels==channels&&stages==12&&result.values.size()==ref.size(),"invalid output shape");
   float delta=0;for(size_t i=0;i<ref.size();i++)delta=std::max(delta,std::abs(ref[i]-result.values[i]));
   std::cout<<"DENSE_NATIVE "<<name<<" max_delta="<<delta<<std::endl;
   require(delta<(task==DenseTask::seg?0.01f:0.002f),"dense reference mismatch");
  }
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
