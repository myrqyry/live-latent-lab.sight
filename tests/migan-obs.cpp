#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <util/platform.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>
namespace {
constexpr uint32_t W=256,H=144;
using Frame=std::vector<uint8_t>;
struct Image {gs_texture_t* t=nullptr;};
const char* name(void*){return "noisy camera fixture";}
uint32_t w(void*){return W;}uint32_t h(void*){return H;}
Frame picture(){
 Frame img(size_t(W)*H*4);
 uint32_t rng=0x7af635ac;
 for(uint32_t y=0;y<H;++y)for(uint32_t x=0;x<W;++x){
  size_t i=(size_t(y)*W+x)*4;
  rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
  int n=int(rng%61)-30;
  int b=(x>85&&x<170?145:65)+(y>80?20:0);
  for(int c=0;c<3;++c)img[i+c]=uint8_t(std::clamp(b+n,0,255));
  img[i+3]=255;
 }
 return img;
}
void* create(obs_data_t*,obs_source_t*){
 auto* out=new Image;
 auto pixels=picture();
 const uint8_t* ptr=pixels.data();
 obs_enter_graphics();out->t=gs_texture_create(W,H,GS_RGBA,1,&ptr,0);obs_leave_graphics();
 return out;
}
void destroy(void* p){
 auto* i=(Image*)p;
 obs_enter_graphics();if(i->t)gs_texture_destroy(i->t);obs_leave_graphics();delete i;
}
void render(void* p,gs_effect_t*){auto* i=(Image*)p;if(i->t)obs_source_draw(i->t,0,0,W,H,false);}
obs_source_info src{
 .id="migan_smoke_source",.type=OBS_SOURCE_TYPE_INPUT,
 .output_flags=OBS_SOURCE_VIDEO,.get_name=name,
 .create=create,.destroy=destroy,.get_width=w,.get_height=h,
 .video_render=render
};
Frame grab(obs_source_t* source){
 obs_enter_graphics();Frame pixels;
 auto* tr=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
 auto* st=gs_stagesurface_create(W,H,GS_RGBA);
 if(tr&&st&&gs_texrender_begin(tr,W,H)){
  gs_projection_push();gs_matrix_push();gs_matrix_identity();
  gs_ortho(0,float(W),0,float(H),-100,100);
  obs_source_video_render(source);
  gs_matrix_pop();gs_projection_pop();gs_texrender_end(tr);
  gs_stage_texture(st,gs_texrender_get_texture(tr));
  uint8_t* p=nullptr;uint32_t stride=0;
  if(gs_stagesurface_map(st,&p,&stride)){
   pixels.resize(size_t(W)*H*4);
   for(size_t row=0;row<H;++row)memcpy(pixels.data()+row*W*4,p+row*stride,W*4);
   gs_stagesurface_unmap(st);
  }
 }
 if(st)gs_stagesurface_destroy(st);if(tr)gs_texrender_destroy(tr);
 obs_leave_graphics();return pixels;
}
double difference(const Frame& a,const Frame& b){
 if(a.size()!=b.size()||a.empty())return -1;
 double total=0;
 for(size_t i=0;i<a.size();i+=4)for(int c=0;c<3;++c)
  total+=std::abs(int(a[i+c])-int(b[i+c]));
 return total / (a.size()/4*3);
}
}
int main(int argc,char**argv){
 if(argc!=4)return 2;
 if(!obs_startup("en-US",nullptr,nullptr))return 3;
 obs_video_info vi{};vi.graphics_module="libobs-opengl";vi.fps_num=30;vi.fps_den=1;
 vi.base_width=W;vi.base_height=H;vi.output_width=W;vi.output_height=H;
 vi.output_format=VIDEO_FORMAT_RGBA;vi.scale_type=OBS_SCALE_DISABLE;
 if(obs_reset_video(&vi)!=OBS_VIDEO_SUCCESS)return 4;
 obs_module_t* module=nullptr;
 if(obs_open_module(&module,argv[1],argv[2])!=MODULE_SUCCESS||
    !obs_init_module(module)){std::cerr<<"MODULE_LOAD_FAILED\n";return 5;}
 obs_register_source(&src);
 auto* source=obs_source_create("migan_smoke_source","test source",nullptr,nullptr);
 if(!source)return 6;
 auto input=grab(source);
 // Fail-open when a model is not configured. Missing weights must not black
 // out or change the webcam (verified through the *actual* OBS render path).
 {
  auto* absent=obs_data_create();
  obs_data_set_bool(absent,"effect_enabled",true);
  obs_data_set_int(absent,"region_x",40);obs_data_set_int(absent,"region_y",20);
  obs_data_set_string(absent,"model_path","/tmp/nonexistent-migan-gguf-model.gguf");
  auto* missing=obs_source_create("lll.sight.migan_inpaint_filter","MI-GAN missing",absent,nullptr);
  obs_data_release(absent);
  if(!missing)return 9;
  obs_source_filter_add(source,missing);
  for(int n=0;n<3;++n){
   auto raw=grab(source);
   if(difference(raw,input)>0.01){
    std::cerr<<"MISSING_MODEL_NOT_PASSTHROUGH\n";return 10;
   }
  }
  obs_source_filter_remove(source,missing);
  obs_source_release(missing);
 }
 // Runtime isolation regression: a worker exiting abnormally must never
 // terminate OBS, and its video must remain the original source.
 {
  setenv("SIGHT_MIGAN_WORKER_SIMULATE_CRASH","1",1);
  auto* bad=obs_data_create();
  obs_data_set_string(bad,"model_path",argv[3]);
  obs_data_set_bool(bad,"effect_enabled",true);
  obs_data_set_int(bad,"region_x",40);obs_data_set_int(bad,"region_y",20);
  obs_data_set_int(bad,"region_width",20);obs_data_set_int(bad,"region_height",50);
  obs_data_set_double(bad,"blend_strength",1.);
  auto* crash=obs_source_create("lll.sight.migan_inpaint_filter","Crashing child",bad,nullptr);
  obs_data_release(bad);
  if(!crash)return 15;
  obs_source_filter_add(source,crash);
  for(int i=0;i<35;++i) {
   auto raw=grab(source);
   if(difference(raw,input)>.01){
     std::cerr<<"CRASHED_WORKER_MODIFIED_VIDEO\n";return 16;
   }
   std::this_thread::sleep_for(std::chrono::milliseconds(65));
  }
  obs_source_filter_remove(source,crash);
  obs_source_release(crash);
  unsetenv("SIGHT_MIGAN_WORKER_SIMULATE_CRASH");
  std::cout<<"CRASHED_WORKER_PASSTHROUGH_PASS\n";
 }
 auto* opts=obs_data_create();
 obs_data_set_string(opts,"model_path",argv[3]);
 obs_data_set_int(opts,"region_x",40);
 obs_data_set_int(opts,"region_y",20);
 obs_data_set_int(opts,"region_width",20);
 obs_data_set_int(opts,"region_height",50);

 obs_data_set_double(opts,"blend_strength",1.0);
 obs_data_set_bool(opts,"effect_enabled",true);
 auto* filter=obs_source_create("lll.sight.migan_inpaint_filter","MI-GAN object removal",opts,nullptr);
 obs_data_release(opts);
 if(!filter){std::cerr<<"FILTER_NOT_REGISTERED\n";return 7;}
 obs_source_filter_add(source,filter);
 bool changed=false;
 for(int j=0;j<60;++j){
  auto output=grab(source);
  double delta=difference(input,output);
  if(j%10==0)std::cout<<"OBS_MIGAN_ATTEMPT "<<j<<" frame_diff="<<delta<<std::endl;
  if(output.size()==input.size()){
   double inside=0,outside=0;
   size_t n_inside=0,n_out=0;
   for(uint32_t y=0;y<H;++y)for(uint32_t x=0;x<W;++x){
    bool masked=(x>=uint32_t(W*.4)&&x<uint32_t(W*.6)&&y>=uint32_t(H*.2)&&y<uint32_t(H*.7));
    size_t i=(size_t(y)*W+x)*4;
    for(int c=0;c<3;++c) {
     int d=std::abs(int(input[i+c])-int(output[i+c]));
     if(masked){inside+=d;++n_inside;}else{outside+=d;++n_out;}
    }
   }
   double inside_mean=inside/std::max<size_t>(1,n_inside);
   double outside_mean=outside/std::max<size_t>(1,n_out);
   if(j%10==0) std::cout<<"OBS_MIGAN_MASK inside="<<inside_mean<<" outside="<<outside_mean<<std::endl;
   if(inside_mean>1.0&&outside_mean<1.0){changed=true;break;}
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
 }
 if(changed){
  // Check a real runtime toggle and a changed mask. This proves the old
  // inpainted ROI never leaks into a newly selected location.
  auto* options=obs_source_get_settings(filter);
  obs_data_set_bool(options,"effect_enabled",false);
  obs_source_update(filter,options);
  bool restored=false;
  for(int n=0;n<15;++n){
   auto disabled=grab(source);
   double d=difference(disabled,input);
   std::cout<<"DISABLE_DELTA "<<n<<" "<<d<<std::endl;
   if(d<0.01){restored=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  if(!restored){std::cerr<<"DISABLED_FILTER_MODIFIED_SOURCE\n";return 11;}
  obs_data_set_int(options,"region_x",10);
  obs_data_set_bool(options,"effect_enabled",true);
  obs_source_update(filter,options);
  obs_data_release(options);
  auto just_changed=grab(source);
  if(difference(just_changed,input)>0.01){
   std::cerr<<"STALE_OUTPUT_VISIBLE_ON_MASK_CHANGE\n";return 12;
  }
  bool reedited=false;
  for(int j=0;j<80;++j){
   auto moved=grab(source);
   // The previous location x=40-60% must stay original after moving the mask.
   double old=0,revised=0;size_t n_old=0,n_new=0;
   for(uint32_t y=0;y<H;++y)for(uint32_t x=0;x<W;++x) {
    size_t i=(size_t(y)*W+x)*4;
    double d=0;
    for(int c=0;c<3;++c)d+=std::abs(int(input[i+c])-int(moved[i+c]));
    if(x>=uint32_t(W*.4)&&x<uint32_t(W*.6)&&y>=uint32_t(H*.2)&&y<uint32_t(H*.7)){
     old+=d;++n_old;
    }
    if(x>=uint32_t(W*.1)&&x<uint32_t(W*.3)&&y>=uint32_t(H*.2)&&y<uint32_t(H*.7)){
     revised+=d;++n_new;
    }
   }
   if(n_old&&n_new&&revised/n_new>3&&old/n_old<1.0){
    reedited=true;break;
   }
   std::this_thread::sleep_for(std::chrono::milliseconds(70));
  }
  if(!reedited){
   std::cerr<<"MOVED_MASK_DID_NOT_REINFER\n";return 13;
  }
  std::cout<<"MIGAN_TOGGLE_AND_MASK_MOVE_PASS\n";
 }
 obs_source_filter_remove(source,filter);
 obs_source_release(filter);obs_source_release(source);
 obs_shutdown();
 std::cout<<"REAL_MIGAN_OBS_FILTER "<<(changed?"PASS":"FAIL")<<std::endl;
 return changed?0:8;
}
