#include <string_view>
#include <callback/proc.h>
#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/platform.h>
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <cerrno>
#include <csignal>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>
namespace {
#ifndef SIGHT_TEST_SOURCE_W
#define SIGHT_TEST_SOURCE_W 256
#define SIGHT_TEST_SOURCE_H 144
#define SIGHT_TEST_CAPTURE_EDGE 256
#endif
constexpr uint32_t W=SIGHT_TEST_SOURCE_W,H=SIGHT_TEST_SOURCE_H;
using Frame=std::vector<uint8_t>;
struct Image {gs_texture_t* t=nullptr;};
std::atomic<uint32_t> frame_w{W}, frame_h{H};
const char* name(void*){return "noisy camera fixture";}
uint32_t w(void*){return frame_w;}uint32_t h(void*){return frame_h;}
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
void render(void* p,gs_effect_t*){auto* i=(Image*)p;if(i->t)obs_source_draw(i->t,0,0,frame_w,frame_h,false);}
obs_source_info src{
 .id="sketch_smoke_source",.type=OBS_SOURCE_TYPE_INPUT,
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
  vec4 clear{};gs_clear(GS_CLEAR_COLOR,&clear,0,0);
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
std::string phase(obs_source_t* filter){
 calldata_t health{};
 const char* value=nullptr;
 auto* proc=obs_source_get_proc_handler(filter);
 if(proc&&proc_handler_call(proc,"sight_model_health_v1",&health))
  calldata_get_string(&health,"phase",&value);
 std::string copy=value?value:"";
 calldata_free(&health);
 return copy;
}
template<class Condition> bool await(Condition condition){
 for(int i=0;i<100;++i){
  if(condition())return true;
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
 }
 return false;
}
int worker_pid(){
 // The isolated fixture has one direct child while the filter is loaded.
 for(const auto& task:std::filesystem::directory_iterator("/proc/self/task")){
  std::ifstream children(task.path()/"children");
  if(int pid=0;children>>pid)return pid;
 }
 return -1;
}
void configure(obs_source_t* filter,const char* model){
 auto* settings=obs_source_get_settings(filter);
 obs_data_set_int(settings,"capture_edge",0);
 obs_data_set_string(settings,"model_path",model);
 obs_source_update(filter,settings);
 obs_data_release(settings);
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
 auto* source=obs_source_create("sketch_smoke_source","test source",nullptr,nullptr);
 if(!source)return 6;
 auto input=grab(source);
 // Fail-open when a model is not configured. Missing weights must not black
 // out or change the webcam (verified through the *actual* OBS render path).
 {
  auto* absent=obs_data_create();
  obs_data_set_bool(absent,"effect_enabled",true);
  obs_data_set_string(absent,"model_path","/tmp/nonexistent-ivme-denoiser-model.onnx");
  auto* missing=obs_source_create("lll.sight.gan_edge_dream_filter","GAN Edge Dream missing",absent,nullptr);
  obs_data_release(absent);
  if(!missing)return 9;
  obs_source_filter_add(source,missing);
  for(int n=0;n<3;++n){
   auto raw=grab(source);
   if(difference(raw,input)>0.01){
    std::cerr<<"MISSING_MODEL_NOT_PASSTHROUGH\n";return 10;
   }
  }
  bool missingReported=false;
  for(int attempt=0;attempt<50&&!missingReported;++attempt){
   calldata_t model_health{};
   auto* proc=obs_source_get_proc_handler(missing);
   const char *phase=nullptr,*error=nullptr;
   if(proc&&proc_handler_call(proc,"sight_model_health_v1",&model_health)&&
      calldata_get_string(&model_health,"phase",&phase)&&phase&&std::string_view(phase)=="failed"&&
      calldata_get_string(&model_health,"error",&error)&&error&&std::string_view(error).find("model file is missing")!=std::string_view::npos)
       missingReported=true;
   calldata_free(&model_health);
   if(!missingReported)std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if(!missingReported){std::cerr<<"MISSING_MODEL_HEALTH_NOT_REPORTED\n";return 24;}
  std::cout<<"MISSING_MODEL_HEALTH_PASS\n";
  obs_source_filter_remove(source,missing);
  obs_source_release(missing);
 }
 {
  setenv("SIGHT_SKETCH_WORKER_SIMULATE_CRASH","1",1);
  auto* settings=obs_data_create();
  obs_data_set_string(settings,"model_path",argv[3]);
  obs_data_set_bool(settings,"effect_enabled",true);
  auto* broken=obs_source_create("lll.sight.gan_edge_dream_filter","Crash isolation",settings,nullptr);
  obs_data_release(settings);
  if(!broken)return 12;
  obs_source_filter_add(source,broken);
  for(int j=0;j<18;++j){
   if(difference(grab(source),input)>.01){
    std::cerr<<"WORKER_CRASH_MODIFIED_VIDEO\n";return 13;
   }
   std::this_thread::sleep_for(std::chrono::milliseconds(40));
  }
  obs_source_filter_remove(source,broken);
  obs_source_release(broken);
  unsetenv("SIGHT_SKETCH_WORKER_SIMULATE_CRASH");
  std::cout<<"SKETCH_WORKER_CRASH_PASS\n";
 }
 auto* opts=obs_data_create();
 obs_data_set_string(opts,"model_path",argv[3]);
 obs_data_set_int(opts,"capture_edge",SIGHT_TEST_CAPTURE_EDGE);
 obs_data_set_int(opts,"edge_threshold",100);
 obs_data_set_double(opts,"blend_strength",1.0);
 obs_data_set_int(opts,"input_mode",0);
 obs_data_set_bool(opts,"effect_enabled",true);
 auto* filter=obs_source_create("lll.sight.gan_edge_dream_filter","GAN Edge Dream",opts,nullptr);
 obs_data_release(opts);
 if(!filter){std::cerr<<"FILTER_NOT_REGISTERED\n";return 7;}
 obs_source_filter_add(source,filter);
 bool changed=false;
 for(int j=0;j<60;++j){
  auto output=grab(source);
  double delta=difference(input,output);
  if(j%10==0)std::cout<<"OBS_SKETCH_ATTEMPT "<<j<<" frame_diff="<<delta<<std::endl;
  if(delta>2 && output.size()==input.size()){changed=true;break;}
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
 }
 if(changed){
  // The filter must restore original video when disabled and when its
  // model worker exits. These are actual libobs frame captures.
  auto* settings=obs_source_get_settings(filter);
  obs_data_set_bool(settings,"effect_enabled",false);
  obs_source_update(filter,settings);
  obs_data_release(settings);
  bool passthrough=false;
  for(int j=0;j<20;++j) {
   if(difference(grab(source),input)<.01){passthrough=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  if(!passthrough){std::cerr<<"DISABLE_NOT_PASSTHROUGH\n";return 11;}
  std::cout<<"SKETCH_DISABLE_PASSTHROUGH_PASS\n";
  // Switching between extracted camera edges and original sketches must
  // discard the old generated frame, not flash the wrong style.
  auto* updated=obs_source_get_settings(filter);
  obs_data_set_int(updated,"input_mode",1);
  obs_data_set_bool(updated,"effect_enabled",true);
  obs_source_update(filter,updated);
  obs_data_release(updated);
  if(difference(grab(source),input)>.01){
   std::cerr<<"STALE_OUTPUT_AFTER_INPUT_MODE_CHANGE\n";return 14;
  }
  bool new_frame=false;
  for(int j=0;j<100;++j){
   if(difference(grab(source),input)>2){new_frame=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(75));
  }
  if(!new_frame){std::cerr<<"SKETCH_MODE_NO_OUTPUT\n";return 15;}
  std::cout<<"SKETCH_MODE_SWITCH_PASS\n";
  configure(filter,argv[3]);
  const int original_worker=worker_pid();
  if(original_worker<0)return 25;
  // Compare with the same tiny fixture without the filter. Keep the existing
  // model loaded and restore the same source to a supported size afterwards.
  obs_source_filter_remove(source,filter);
  frame_w=16;frame_h=16;
  const auto tiny=grab(source);
  obs_source_filter_add(source,filter);
  bool tiny_passthrough=!tiny.empty();
  for(int j=0;j<15;++j){
   tiny_passthrough &= std::abs(difference(tiny,grab(source)))<.01;
   std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  const bool tiny_ok=tiny_passthrough&&phase(filter)=="loaded"&&worker_pid()==original_worker;
  if(!tiny_ok){
   std::cerr<<"NATIVE_TINY_FRAME_KILLED_WORKER phase="<<phase(filter)<<"\n";
   configure(filter,"");
   if(!await([&]{return phase(filter)=="unselected";}))return 26;
   configure(filter,argv[3]);
  }
  frame_w=W;frame_h=H;
  if(!await([&]{return difference(grab(source),input)>2;}))return 28;
  if(tiny_ok){
   if(worker_pid()!=original_worker)return 28;
   std::cout<<"NATIVE_TINY_PASSTHROUGH_AND_SAME_WORKER_RECOVERY_PASS\n";
  }

  bool lifecycle_ok=true;
  for(const char* replacement:{"","/proc/self/edge-dream-no-such-model"}){
   const int pid=worker_pid();
   if(pid<0)return 29;
   configure(filter,replacement);
   const std::string expected=*replacement?"failed":"unselected";
   const bool reaped=await([&]{return phase(filter)==expected&&kill(pid,0)==-1&&errno==ESRCH;});
   if(!reaped){
    std::cerr<<"MODEL_PATH_CHANGE_LEFT_WORKER_RUNNING phase="<<phase(filter)<<"\n";
    lifecycle_ok=false;
   }
   if(std::abs(difference(grab(source),input))>=.01)return 30;
   configure(filter,argv[3]);
   if(!await([&]{return phase(filter)=="loaded"&&difference(grab(source),input)>2;}))
    return 31;
  }
  if(!lifecycle_ok)return 32;
  std::cout<<"CLEAR_AND_INVALID_MODEL_REAP_AND_RELOAD_PASS\n";
  if(!tiny_ok)return 26;

 }
 obs_source_filter_remove(source,filter);
 obs_source_release(filter);obs_source_release(source);
 obs_shutdown();
 std::cout<<"REAL_GAN_SKETCH_OBS_FILTER "<<(changed?"PASS":"FAIL")<<std::endl;
 return changed?0:8;
}
