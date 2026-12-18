#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <util/platform.h>
#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <link.h>
#include <mutex>
#include <string>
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
std::atomic<bool> alternate{false};
std::mutex ui_mutex;
std::vector<std::pair<obs_task_t,void*>> ui_tasks;
void queue_ui(obs_task_t task,void* param,bool wait){
 if(!task)return;
 if(wait){std::cerr<<"Unexpected synchronous UI task\n";std::abort();}
 std::lock_guard lock(ui_mutex);ui_tasks.emplace_back(task,param);
}
void drain_ui(){
 std::vector<std::pair<obs_task_t,void*>> tasks;
 {std::lock_guard lock(ui_mutex);tasks.swap(ui_tasks);}
 for(const auto& t:tasks)t.first(t.second);
}
int runtime_count(){
 int count=0;
 dl_iterate_phdr([](dl_phdr_info* info,size_t,void* value){
  const auto name=std::filesystem::path(info->dlpi_name).filename().string();
  if(name=="libonnxruntime.so"||name.starts_with("libonnxruntime.so.")){
   ++*static_cast<int*>(value);std::cout<<"IVME_SHARED_ORT "<<info->dlpi_name<<"\n";
  }
  return 0;
 },&count);
 return count;
}
struct Image {gs_texture_t* t=nullptr,*alt=nullptr;};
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
 obs_enter_graphics();out->t=gs_texture_create(W,H,GS_RGBA,1,&ptr,0);
 for(size_t i=0;i<pixels.size();i+=4)for(int c=0;c<3;++c)pixels[i+c]=255-pixels[i+c];
 out->alt=gs_texture_create(W,H,GS_RGBA,1,&ptr,0);obs_leave_graphics();
 return out;
}
void destroy(void* p){
 auto* i=(Image*)p;
 obs_enter_graphics();if(i->t)gs_texture_destroy(i->t);if(i->alt)gs_texture_destroy(i->alt);obs_leave_graphics();delete i;
}
void render(void* p,gs_effect_t*){auto* i=(Image*)p;auto* tex=alternate?i->alt:i->t;if(tex)obs_source_draw(tex,0,0,W,H,false);}
obs_source_info src{
 .id="ivme_smoke_source",.type=OBS_SOURCE_TYPE_INPUT,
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
 obs_leave_graphics();drain_ui();return pixels;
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
 if(!obs_startup("en-US",std::getenv("SIGHT_SMOKE_MODULE_CONFIG_ROOT"),nullptr))return 3;
 obs_set_ui_task_handler(queue_ui);
 obs_video_info vi{};vi.graphics_module="libobs-opengl";vi.fps_num=30;vi.fps_den=1;
 vi.base_width=W;vi.base_height=H;vi.output_width=W;vi.output_height=H;
 vi.output_format=VIDEO_FORMAT_RGBA;vi.scale_type=OBS_SCALE_DISABLE;
 if(obs_reset_video(&vi)!=OBS_VIDEO_SUCCESS)return 4;
 obs_module_t* module=nullptr;
 if(obs_open_module(&module,argv[1],argv[2])!=MODULE_SUCCESS||
    !obs_init_module(module)){std::cerr<<"MODULE_LOAD_FAILED\n";return 5;}
 const char* expected=std::getenv("IVME_TEST_EXPECT_DEFAULT");
 if(expected){
  auto* defaults=obs_get_source_defaults("lll.sight.ivme_denoise_filter");
  const bool ok=defaults&&std::string(obs_data_get_string(defaults,"model_path"))==expected;
  if(defaults)obs_data_release(defaults);
  if(!ok){std::cerr<<"IVME_PERSISTENT_MODEL_DEFAULT_FAIL\n";return 18;}
  std::cout<<"IVME_PERSISTENT_MODEL_DEFAULT_PASS\n";
 }
 obs_register_source(&src);
 auto* source=obs_source_create("ivme_smoke_source","test source",nullptr,nullptr);
 if(!source)return 6;
 auto input=grab(source);
 // Fail-open when a model is not configured. Missing weights must not black
 // out or change the webcam (verified through the *actual* OBS render path).
 {
  auto* absent=obs_data_create();
  obs_data_set_bool(absent,"effect_enabled",true);
  obs_data_set_string(absent,"model_path","/tmp/nonexistent-ivme-denoiser-model.onnx");
  auto* missing=obs_source_create("lll.sight.ivme_denoise_filter","Ivme missing",absent,nullptr);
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
 const bool roi=std::getenv("IVME_TEST_ROI")!=nullptr;
 const bool tiled=std::getenv("IVME_TEST_TILED")!=nullptr;
 const bool cuda=std::getenv("IVME_TEST_CUDA")!=nullptr;
 if(tiled||cuda||roi){
  auto* props=obs_get_source_properties("lll.sight.ivme_denoise_filter");
  const bool has=props&&obs_properties_get(props,"cuda_backend")&&obs_properties_get(props,"tiled_inference")&&(!roi||obs_properties_get(props,"restoration_region"));
  if(props)obs_properties_destroy(props);
  if(!has){std::cerr<<"IVME_RESTORATION_CONTROLS_MISSING\n";return 16;}
 }
 auto* opts=obs_data_create();
 obs_data_set_string(opts,"model_path",argv[3]);
 obs_data_set_int(opts,"capture_edge",SIGHT_TEST_CAPTURE_EDGE);
 obs_data_set_bool(opts,"cuda_backend",cuda);
 obs_data_set_bool(opts,"tiled_inference",tiled);
 if(roi){
  obs_data_set_bool(opts,"region_enabled",true);
  obs_data_set_double(opts,"region_x",.25);
  obs_data_set_double(opts,"region_y",.25);
  obs_data_set_double(opts,"region_width",.25);
  obs_data_set_double(opts,"region_height",.25);
 }
 alternate=true;const auto live_alt=grab(source);alternate=false;
 obs_data_set_double(opts,"noise_sigma",25.0);
 obs_data_set_double(opts,"blend_strength",1.0);
 // Stop-motion: explicitly retain last successful image across slow inference.
 obs_data_set_bool(opts,"hold_last_output",true);
 auto* filter=obs_source_create("lll.sight.ivme_denoise_filter","Ivme Denoise",opts,nullptr);
 obs_data_release(opts);
 if(!filter){std::cerr<<"FILTER_NOT_REGISTERED\n";return 7;}
 obs_source_filter_add(source,filter);
 obs_source_t* sketch_source=nullptr,*sketch_filter=nullptr;
 bool shared_ok=true;
 if(const char* path=std::getenv("IVME_TEST_SHARED_ANIMEGAN")){
  sketch_source=obs_source_create("ivme_smoke_source","Concurrent sketch source",nullptr,nullptr);
  auto* cfg=obs_data_create();obs_data_set_string(cfg,"model_path",path);
  obs_data_set_int(cfg,"detail_size",256);
  sketch_filter=obs_source_create("lll.sight.neural_enhance_filter","Concurrent sketch",cfg,nullptr);
  obs_data_release(cfg);
  if(!sketch_source||!sketch_filter)return 19;
  obs_source_filter_add(sketch_source,sketch_filter);obs_source_inc_showing(sketch_source);
  shared_ok=false;
 }
 if(roi){
  auto inspect=[&](const Frame& actual,const Frame& dry,unsigned left){
   if(actual.size()!=dry.size()||actual.empty())return false;
   double diff=0;size_t samples=0;
   for(unsigned y=0;y<H;++y)for(unsigned x=0;x<W;++x){
    const size_t i=(size_t(y)*W+x)*4;
    const bool inside=x>=left&&x<left+W/4&&y>=H/4&&y<H/2;
    if(actual[i+3]!=dry[i+3])return false;
    for(unsigned c=0;c<3;++c){
     const auto delta=std::abs(int(actual[i+c])-int(dry[i+c]));
     if(!inside&&delta)return false;
     if(inside){diff+=delta;++samples;}
    }
   }
   return samples&&diff/samples>2.;
  };
  auto pump=[&](unsigned left){
   for(unsigned i=0;i<180;++i){
    if(sketch_source&&difference(grab(sketch_source),input)>2)shared_ok=true;
    if(inspect(grab(source),input,left)&&shared_ok)return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
   }return false;
  };
  const bool first=pump(W/4);
  if(std::getenv("IVME_TEST_CALIBRATION")){
   auto* props=obs_source_properties(filter);
   auto* start=obs_properties_get(props,"sigma_calibration_start");
   auto* refresh=obs_properties_get(props,"sigma_calibration_refresh");
   auto* apply=obs_properties_get(props,"sigma_calibration_apply");
   auto* state=obs_properties_get(props,"sigma_calibration_status");
   if(!first||!start||!refresh||!apply||!state||obs_property_enabled(apply)||
      !obs_property_button_clicked(start,filter))return 30;
   for(unsigned n=0;n<60;++n){
    grab(source);obs_property_button_clicked(refresh,filter);
    if(obs_property_enabled(apply))break;
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
   }
   auto sigma=[&]{auto* cfg=obs_source_get_settings(filter);
      const auto value=obs_data_get_double(cfg,"noise_sigma");obs_data_release(cfg);return value;};
   const std::string message=obs_property_description(state);
   if(sigma()!=25.||!obs_property_enabled(apply)||!obs_property_button_clicked(apply,filter)||
      sigma()<14.||sigma()>23.||obs_property_enabled(apply)){
    std::cerr<<"IVME_CALIBRATION_FAIL "<<message<<" sigma="<<sigma()<<"\n";return 31;
   }
   std::cout<<"IVME_CALIBRATION_PASS retained_manual=25 explicit_apply="<<sigma()<<"\n";
   // Restore the existing smoke's configuration and redraw before ROI tests.
   auto* cfg=obs_source_get_settings(filter);
   obs_data_set_double(cfg,"noise_sigma",25.);
   obs_source_update(filter,nullptr);obs_data_release(cfg);
   obs_properties_destroy(props);
   if(!pump(W/4))return 32;
  }
  // Hold mode must not freeze pixels outside the selected region.
  alternate=true;const bool outside_live=inspect(grab(source),live_alt,W/4);alternate=false;
  auto* settings=obs_source_get_settings(filter);
  obs_data_set_double(settings,"region_x",.5);
  obs_source_update(filter,settings);obs_data_release(settings);
  const bool moved=pump(W/2);
  settings=obs_source_get_settings(filter);obs_data_set_bool(settings,"effect_enabled",false);
  obs_source_update(filter,settings);obs_data_release(settings);
  bool disabled=false;
  for(int i=0;i<30;++i){if(grab(source)==input){disabled=true;break;}std::this_thread::sleep_for(std::chrono::milliseconds(20));}
  bool single=true;
  if(sketch_source){
   single=runtime_count()==1;
   calldata_t stats{};
   const bool called=proc_handler_call(obs_source_get_proc_handler(sketch_filter),"sight_inference_status_v1",&stats);
   const char* backend=calldata_string(&stats,"backend");
   const bool sketch_cuda=called&&backend&&std::string(backend).find("CUDA")!=std::string::npos&&calldata_int(&stats,"successes")>0;
   calldata_free(&stats);
   if(cuda)shared_ok=shared_ok&&sketch_cuda;
   std::cout<<"IVME_SHARED_SKETCH_CUDA "<<sketch_cuda<<"\n";
   std::cout<<"IVME_SHARED_RUNTIME sketch_transformed="<<shared_ok<<" one_ort="<<single<<"\n";
   obs_source_dec_showing(sketch_source);
   obs_source_filter_remove(sketch_source,sketch_filter);
   obs_source_release(sketch_filter);obs_source_release(sketch_source);
  }
  const bool ok=first&&outside_live&&moved&&disabled&&shared_ok&&single;
  std::cout<<"IVME_REGION_OBS first="<<first<<" live_outside="<<outside_live<<" moved="<<moved<<" disabled="<<disabled<<" PASS="<<ok<<"\n";
  obs_source_filter_remove(source,filter);obs_source_release(filter);obs_source_release(source);drain_ui();obs_wait_for_destroy_queue();drain_ui();obs_shutdown();return ok?0:17;
 }
 bool changed=false;
 for(int j=0;j<180;++j){
  auto output=grab(source);
  double delta=difference(input,output);
  if(j%10==0)std::cout<<"OBS_IVME_ATTEMPT "<<j<<" frame_diff="<<delta<<std::endl;
  if(delta>2 && output.size()==input.size()){changed=true;break;}
  std::this_thread::sleep_for(std::chrono::milliseconds(120));
 }
 if(changed){
  // Changing capture size and sigma must invalidate previously completed
  // output, then produce a newly computed result at the selected size.
  auto* settings=obs_source_get_settings(filter);
  obs_data_set_int(settings,"capture_edge",128);
  obs_data_set_double(settings,"noise_sigma",40.0);
  obs_source_update(filter,settings);
  obs_data_release(settings);
  bool cleared=false;
  for(int i=0;i<14;++i){
   const double d=difference(grab(source),input);
   if(d<0.01){cleared=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if(!cleared){
   std::cerr<<"IVME_STALE_OUTPUT_AFTER_SETTINGS_UPDATE\n";return 12;
  }
  bool updated=false;
  for(int i=0;i<90;++i){
   if(difference(grab(source),input)>2){updated=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(120));
  }
  if(!updated){
   std::cerr<<"IVME_NO_OUTPUT_AFTER_SETTINGS_UPDATE\n";return 13;
  }
  std::cout<<"IVME_SETTINGS_INVALIDATION_PASS\n";
  // No rendering while sleeping: this tests output persistence, not
  // whether a worker can generate another frame before the stale timeout.
  std::this_thread::sleep_for(std::chrono::milliseconds(3200));
  if(difference(grab(source),input)<=2){
   std::cerr<<"IVME_SLOW_FRAME_NOT_HELD\n";return 14;
  }
  std::cout<<"IVME_SLOW_FRAME_HOLD_PASS\n";
  // Critical safety: disabled effect must show current source even in Hold mode.
  settings=obs_source_get_settings(filter);
  obs_data_set_bool(settings,"effect_enabled",false);
  obs_source_update(filter,settings);
  obs_data_release(settings);
  bool disabled=false;
  for(int k=0;k<20;++k){
   if(difference(grab(source),input)<0.01){disabled=true;break;}
   std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if(!disabled){std::cerr<<"IVME_HOLD_IGNORED_DISABLE\n";return 15;}
  std::cout<<"IVME_HOLD_DISABLE_PASSTHROUGH_PASS\n";
 }
 obs_source_filter_remove(source,filter);
 obs_source_release(filter);obs_source_release(source);
 obs_shutdown();
 std::cout<<"REAL_IVME_OBS_FILTER "<<(changed?"PASS":"FAIL")<<std::endl;
 return changed?0:8;
}
