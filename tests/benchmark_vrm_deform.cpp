// Compare the actual historic CPU deformation and current workspace path.
#include "vrm/vrm_asset.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace sight::vrm;
#ifndef SIGHT_VRM_COMPARE_RUST
namespace sight::vrm {
std::vector<FrameSurface> baseline_deform(const Asset&,const Pose&);
}
#endif
using Clock=std::chrono::steady_clock;
static bool exact(const std::vector<FrameSurface>& a,
                  const std::vector<FrameSurface>& b) {
  if(a.size()!=b.size())return false;
  for(size_t s=0;s<a.size();++s){
    if(a[s].positions.size()!=b[s].positions.size())return false;
    for(size_t i=0;i<a[s].positions.size();++i){
      auto &x=a[s].positions[i], &y=b[s].positions[i];
      if(!std::isfinite(x.x)||!std::isfinite(x.y)||!std::isfinite(x.z)||
         std::memcmp(&x.x,&y.x,sizeof(float))||
         std::memcmp(&x.y,&y.y,sizeof(float))||
         std::memcmp(&x.z,&y.z,sizeof(float)))return false;
    }
  }
  return true;
}
static double quantile(std::vector<double> samples,double q) {
  std::sort(samples.begin(),samples.end());
  return samples[size_t(q*(samples.size()-1))];
}
int main(int argc,char** argv){
  if(argc!=2){std::cerr<<"usage: benchmark model.vrm\n";return 2;}
  Asset a;
  std::string err;
  if(!load(argv[1],a,err)){std::cerr<<err<<"\n";return 3;}
  size_t vertices=0, triangles=0, targets=0;
  for(const auto& s:a.surfaces){
    vertices+=s.vertices.size();triangles+=s.triangles.size()/3;
    targets+=s.morph_positions.size();
  }
  constexpr int warmup=8, frames=120;
  DeformWorkspace ws;
#ifdef SIGHT_VRM_COMPARE_RUST
  DeformWorkspace cpp;
  uint64_t rust_surfaces=0, cpp_surfaces=0, palette_stages=0, palette_matrices=0;
#endif
  std::vector<double> old_ms,new_ms;
  uint64_t growths=0,products=0,influences=0;
  for(int step=0;step<warmup+frames;++step){
    Pose pose;
    size_t n=0;
    for(const auto& [name,id]:a.bones){
      float t=float(step)*.11f+float(n++)*.07f;
      pose.bone_rotation[name]=from_euler(.18f*std::sin(t),.12f*std::cos(t),.1f*std::sin(t*.7f));
    }
    // Animate up to three authored expression keys in a changing pattern.
    n=0;
    for(const auto& [name,binds]:a.expressions){
      if((n++ + size_t(step/15))%std::max<size_t>(1,a.expressions.size())<3)
        pose.expressions[name]=.5f+.4f*std::sin(float(step)*.13f+float(n));
    }
#ifdef SIGHT_VRM_COMPARE_RUST
    const auto &old=cpp.frame;
#else
    std::vector<FrameSurface> old;
#endif
    DeformStats stats;
    double before=0,after=0;
    auto original=[&]{
      auto start=Clock::now();
#ifdef SIGHT_VRM_COMPARE_RUST
      deform_into(a,pose,cpp);
#else
      old=baseline_deform(a,pose);
#endif
      before=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    auto optimized=[&]{
      auto start=Clock::now();
#ifdef SIGHT_VRM_COMPARE_RUST
      deform_into(a,pose,ws,nullptr,DeformBackend::Auto);
#else
      deform_into(a,pose,ws);
#endif
      after=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    };
    if(step%2){optimized();original();}else{original();optimized();}
    if(!exact(old,ws.frame)){std::cerr<<"FAIL: position mismatch at pose "<<step<<"\n";return 4;}
    if(step>=warmup){
      old_ms.push_back(before);new_ms.push_back(after);
      // Counters collected outside the timed region.
#ifdef SIGHT_VRM_COMPARE_RUST
      deform_into(a,pose,ws,&stats,DeformBackend::Auto);
      rust_surfaces+=ws.rust_surfaces;cpp_surfaces+=ws.cpp_surfaces;
      palette_stages+=stats.rust_palette_stages;palette_matrices+=stats.rust_palette_matrices;
#else
      deform_into(a,pose,ws,&stats);
#endif
      growths+=stats.workspace_growths;products+=stats.joint_matrix_products;
      influences+=stats.skin_influences;
    }
  }
  const double b=quantile(old_ms,.5),o=quantile(new_ms,.5);
  std::cout<<"VRM_BENCH vertices="<<vertices<<" triangles="<<triangles
      <<" surfaces="<<a.surfaces.size()<<" targets="<<targets
      <<" bones="<<a.bones.size()<<" frames="<<frames
#ifdef SIGHT_VRM_COMPARE_RUST
      <<" cpp_median_ms="<<b<<" hybrid_median_ms="<<o
      <<" cpp_p95_ms="<<quantile(old_ms,.95)
      <<" hybrid_p95_ms="<<quantile(new_ms,.95)
      <<" rust_surfaces="<<rust_surfaces<<" cpp_surfaces="<<cpp_surfaces
      <<" rust_palette_stages="<<palette_stages<<" rust_palette_matrices="<<palette_matrices
#else
      <<" baseline_median_ms="<<b<<" optimized_median_ms="<<o
      <<" baseline_p95_ms="<<quantile(old_ms,.95)
      <<" optimized_p95_ms="<<quantile(new_ms,.95)
#endif
      <<" median_speedup="<<b/o<<" joint_products="<<products
      <<" influences="<<influences<<" steady_growths="<<growths<<" exact=1\n";
}
