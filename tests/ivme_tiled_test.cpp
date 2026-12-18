#include "core/onnx_ivme_denoiser.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"FAIL %s: %s\n",#x,d.last_error().c_str());return 1;}}while(false)
int main(int argc,char**argv){
 if(argc!=3)return 2;
 lll::OnnxIvmeDenoiser d;
 const bool cuda=std::string(argv[2])=="cuda";
 CHECK(d.load(argv[1],cuda));
 CHECK(d.using_cuda()==cuda);
 constexpr unsigned w=384,h=240;
 std::vector<uint8_t> clean(w*h*3),noisy(clean.size());
 unsigned rng=1234567;
 for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<3;++c){
  auto i=(y*w+x)*3+c;
  clean[i]=uint8_t(60+(x>120?65:0)+(y>110?35:0)+10*c);
  rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
  noisy[i]=uint8_t(std::clamp(int(clean[i])+int(rng%61)-30,0,255));
 }
 std::vector<uint8_t> tiled,whole;
 auto now=std::chrono::steady_clock::now();
 CHECK(d.denoise_tiled(noisy.data(),w,h,25.f,tiled,256));
 auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-now).count();
 CHECK(tiled.size()==noisy.size());
 // CPU ORT has shape-specialized kernels; reset before comparing direct.
 CHECK(d.load(argv[1],cuda));
 CHECK(d.denoise(noisy.data(),w,h,25.f,whole));
 double mse0=0,mse1=0,mae=0;
 for(size_t i=0;i<tiled.size();++i){
  mse0+=std::pow(double(noisy[i])-clean[i],2);
  mse1+=std::pow(double(tiled[i])-clean[i],2);
  mae+=std::abs(int(tiled[i])-int(whole[i]));
 }
 mse0/=tiled.size();mse1/=tiled.size();mae/=tiled.size();
 printf("IVME_TILE backend=%s input_mse=%.3f tiled_mse=%.3f direct_mae=%.3f elapsed_ms=%.1f\n",cuda?"cuda":"cpu",mse0,mse1,mae,ms);
 CHECK(mse1<mse0*.65&&mae<5.);
 CHECK(d.load(argv[1],cuda));
 auto untouched=tiled;
 unsigned calls=0;
 CHECK(!d.denoise_tiled(noisy.data(),w,h,25.f,tiled,256,[&]{return ++calls>1;}));
 CHECK(tiled==untouched);
 CHECK(!d.denoise_tiled(noisy.data(),8192,8192,25.f,tiled,256));
 CHECK(!d.denoise_tiled(noisy.data(),w,h,25.f,tiled,128));
 CHECK(tiled==untouched);
 // An isolated 96x96 ROI requires just one fixed model window.
 CHECK(d.load(argv[1],cuda));
 const lll::IvmeRegion region{125,80,96,96};
 unsigned visits=0;
 std::vector<uint8_t> roi;
 CHECK(d.denoise_region(noisy.data(),w,h,25.f,roi,region,[&]{++visits;return false;}));
 CHECK(roi.size()==noisy.size()&&visits==2);
 double before=0,after=0;size_t changed=0;
 for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<3;++c){
  auto i=(y*w+x)*3+c;
  if(x>=125&&x<221&&y>=80&&y<176){
    before+=std::pow(double(noisy[i])-clean[i],2);
    after+=std::pow(double(roi[i])-clean[i],2);
    changed+=roi[i]!=noisy[i];
  }else CHECK(roi[i]==noisy[i]);
 }
 CHECK(after<before*.65&&changed>1000);
 const auto valid_roi=roi;
 CHECK(!d.denoise_region(noisy.data(),w,h,25.f,roi,{w-1,0,2,96}));
 CHECK(roi==valid_roi);
 printf("IVME_ROI one_tile=1 changed=%zu mse_ratio=%.4f outside_exact=1\n",changed,after/before);
 // Invalid explicit CUDA requests must never become a CPU session.
 if(!cuda){
  const char* providers=std::getenv("IVME_TEST_NO_CUDA");
  if(providers){CHECK(!d.load(argv[1],true));CHECK(!d.ready());}
 }
 puts("IVME_TILED_PASS=1");return 0;
}
