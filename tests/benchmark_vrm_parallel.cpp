// Experimental two-lane deformation benchmark. Not part of OBS runtime.
#include "vrm/vrm_asset.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <iostream>
#include <mutex>
#include <numeric>
#include <thread>
using namespace sight::vrm;
using Clock = std::chrono::steady_clock;

struct Partition {
  Asset asset;
  DeformWorkspace workspace;
  std::vector<size_t> original;
  uint64_t cost=0;
};

static std::array<Partition,2> partition(const Asset& a) {
  std::array<Partition,2> lanes;
  for(auto &lane:lanes){
    // Deformation needs neither decoded images nor materials.
    lane.asset.vrm_version=a.vrm_version;
    lane.asset.nodes=a.nodes;
    lane.asset.skins=a.skins;
    lane.asset.bones=a.bones;
    lane.asset.expressions=a.expressions;
  }
  std::vector<size_t> order(a.surfaces.size());
  std::iota(order.begin(),order.end(),0);
  auto cost=[&](size_t i){
    const auto &s=a.surfaces[i];
    return uint64_t(s.vertices.size())*(s.skin>=0?4:1);
  };
  std::stable_sort(order.begin(),order.end(),[&](size_t x,size_t y){return cost(x)>cost(y);});
  for(size_t i:order){
    auto &lane=lanes[lanes[0].cost<=lanes[1].cost?0:1];
    lane.asset.surfaces.push_back(a.surfaces[i]);
    lane.original.push_back(i);
    lane.cost+=std::max<uint64_t>(1,cost(i));
  }
  return lanes;
}

// One persistent helper. Every submission is joined before returning.
// Worker owns no graphics resources and never accesses the caller lane.
class Helper {
  Partition &lane_;
  std::mutex mutex_;
  std::condition_variable cv_;
  const Pose *job_=nullptr;
  std::exception_ptr failure_;
  bool stopping_=false;
  std::thread worker_;
  void loop(){
    std::unique_lock lock(mutex_);
    for(;;){
      cv_.wait(lock,[&]{return stopping_||job_;});
      if(stopping_)return;
      const Pose *pose=job_;
      lock.unlock();
      std::exception_ptr error;
      try {deform_into(lane_.asset,*pose,lane_.workspace,nullptr,DeformBackend::Auto);}
      catch(...){error=std::current_exception();}
      lock.lock();
      failure_=error;
      job_=nullptr;
      cv_.notify_all();
    }
  }
public:
  explicit Helper(Partition &lane):lane_(lane),worker_([this]{loop();}){}
  Helper(const Helper&)=delete;
  Helper& operator=(const Helper&)=delete;
  ~Helper(){
    {std::lock_guard lock(mutex_);stopping_=true;}
    cv_.notify_all();
    worker_.join();
  }
  void evaluate(const Pose& pose,Partition& caller){
    {
      std::lock_guard lock(mutex_);
      job_=&pose;
      failure_=nullptr;
    }
    cv_.notify_one();
    std::exception_ptr error;
    try {deform_into(caller.asset,pose,caller.workspace,nullptr,DeformBackend::Auto);}
    catch(...){error=std::current_exception();}
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock,[&]{return !job_;});
      if(!error)error=failure_;
    }
    if(error)std::rethrow_exception(error);
  }
};

static bool exact(const DeformWorkspace& serial,const std::array<Partition,2>& lanes){
  std::vector<bool> seen(serial.frame.size(),false);
  for(const auto &lane:lanes){
    if(lane.original.size()!=lane.workspace.frame.size())return false;
    for(size_t s=0;s<lane.original.size();++s){
      size_t i=lane.original[s];
      if(i>=seen.size()||seen[i])return false;
      seen[i]=true;
      const auto &a=serial.frame[i].positions,&b=lane.workspace.frame[s].positions;
      if(a.size()!=b.size())return false;
      for(size_t v=0;v<a.size();++v){
        if(!std::isfinite(a[v].x)||!std::isfinite(a[v].y)||!std::isfinite(a[v].z)||
           std::memcmp(&a[v].x,&b[v].x,sizeof(float))||
           std::memcmp(&a[v].y,&b[v].y,sizeof(float))||
           std::memcmp(&a[v].z,&b[v].z,sizeof(float)))return false;
      }
    }
  }
  return std::all_of(seen.begin(),seen.end(),[](bool v){return v;});
}

static double quantile(std::vector<double> x,double q){
  std::sort(x.begin(),x.end());
  return x[size_t(q*(x.size()-1))];
}
int main(int argc,char** argv){
  if(argc!=2)return 2;
  Asset asset;
  std::string error;
  if(!load(argv[1],asset,error)){std::cerr<<error<<"\n";return 3;}
  auto lanes=partition(asset);
  Helper helper(lanes[1]);
  DeformWorkspace serial;
  std::vector<double> one,two;
  constexpr int warmup=12, measured=240;
  for(int step=0;step<warmup+measured;++step){
    Pose pose;
    size_t n=0;
    for(const auto &[name,id]:asset.bones){
      float t=float(step)*.11f+float(n++)*.07f;
      pose.bone_rotation[name]=from_euler(.18f*std::sin(t),.12f*std::cos(t),.1f*std::sin(t*.7f));
    }
    n=0;
    for(const auto &[name,binds]:asset.expressions)
      if((n++ + size_t(step/15))%std::max<size_t>(1,asset.expressions.size())<3)
        pose.expressions[name]=.5f+.4f*std::sin(float(step)*.13f+float(n));
    double a=0,b=0;
    auto single=[&]{
      auto start=Clock::now();
      deform_into(asset,pose,serial,nullptr,DeformBackend::Auto);
      a=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    auto parallel=[&]{
      auto start=Clock::now();
      helper.evaluate(pose,lanes[0]);
      b=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    if(step%2){single();parallel();}else{parallel();single();}
    if(!exact(serial,lanes)){std::cerr<<"position mismatch at pose "<<step<<"\n";return 4;}
    if(step>=warmup){one.push_back(a);two.push_back(b);}
  }
  std::cout<<"VRM_PARALLEL_PROBE poses="<<measured
     <<" lanes="<<lanes[0].original.size()<<","<<lanes[1].original.size()
     <<" estimated_cost="<<lanes[0].cost<<","<<lanes[1].cost
     <<" serial_median_ms="<<quantile(one,.5)<<" parallel_median_ms="<<quantile(two,.5)
     <<" serial_p95_ms="<<quantile(one,.95)<<" parallel_p95_ms="<<quantile(two,.95)
     <<" median_speedup="<<quantile(one,.5)/quantile(two,.5)<<" exact=1\n";
}
