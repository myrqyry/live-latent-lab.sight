#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/platform.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "core/onnx_ivme_denoiser.hpp"
#include "core/ivme-noise-estimate.hpp"
#include "common/preferences.hpp"

namespace {
constexpr auto NAME="lll.sight Camera Denoise (Ivme)";
constexpr auto MODEL="model_path";
constexpr auto EDGE="capture_edge";
constexpr auto SIGMA="noise_sigma";
constexpr auto STRENGTH="blend_strength";
constexpr auto ENABLED="effect_enabled";
constexpr auto HOLD="hold_last_output";
constexpr auto CUDA="cuda_backend";
constexpr auto TILED="tiled_inference";
constexpr uint64_t MAX_AGE_MS=2500;
uint64_t now_ms(){
 return std::chrono::duration_cast<std::chrono::milliseconds>(
   std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint32_t cap_edge(int64_t value){
 switch(value){
 case 0:case 128:case 192:case 256:case 384:case 512:
 case 640:case 768:case 1024:case 1280:case 1920:return uint32_t(value);
 default:return 256;
 }
}
std::pair<uint32_t,uint32_t> size_for(uint32_t w,uint32_t h,uint32_t requested,bool tiled){
 if(!w||!h||(!tiled&&requested==1920))return {0,0};
 // This CPU ONNX model consumed ~4GB and ~8s at 1280x720 on this PC.
 // The 1024px original per-axis cap was arbitrary; the 1MP budget is not.
 const uint32_t max_dimension=tiled?1920:1280;
 const uint64_t max_pixels=tiled?1920ULL*1080:1024ULL*1024;
 if(requested==0){
  if(w>max_dimension||h>max_dimension||uint64_t(w)*h>max_pixels||
     w<32||h<32||(!tiled&&((w%4)||(h%4))))return {0,0};
  return {w,h};
 }
 const uint32_t large=std::max(w,h);
 const uint32_t effective=std::min({large,requested,max_dimension});
 auto align=[&](uint32_t v){
  uint32_t raw=uint32_t((uint64_t(v)*effective+large/2)/large);
  return std::max(32u,(raw+2u)/4u*4u);
 };
 const auto out_w=align(w),out_h=align(h);
 if(out_w>max_dimension||out_h>max_dimension||
    uint64_t(out_w)*out_h>max_pixels)return {0,0};
 return {out_w,out_h};
}
struct RegionSettings {
 bool enabled=false;
 double x=.25,y=.25,width=.5,height=.5;
 bool operator==(const RegionSettings&) const=default;
};
RegionSettings read_region(obs_data_t* data){
 auto value=[&](const char* name,double fallback,double lo,double hi){
  const double v=obs_data_get_double(data,name);
  return std::isfinite(v)?std::clamp(v,lo,hi):fallback;
 };
 return {obs_data_get_bool(data,"region_enabled"),value("region_x",.25,0.,.99),
   value("region_y",.25,0.,.99),value("region_width",.5,.01,1.),
   value("region_height",.5,.01,1.)};
}
lll::IvmeRegion pixels_for(const RegionSettings& region,uint32_t w,uint32_t h){
 if(!region.enabled)return {0,0,w,h};
 const auto x=std::min(w-1,uint32_t(std::floor(region.x*w)));
 const auto y=std::min(h-1,uint32_t(std::floor(region.y*h)));
 const auto right=std::clamp(uint32_t(std::ceil((region.x+region.width)*w)),x+1,w);
 const auto bottom=std::clamp(uint32_t(std::ceil((region.y+region.height)*h)),y+1,h);
 return {x,y,right-x,bottom-y};
}
struct Filter {
 obs_source_t* source=nullptr;
 std::mutex control_mutex;
 std::condition_variable cv;
 std::thread worker;
 bool stopping=false, load_required=false, frame_ready=false;
 std::string wanted_path;
 std::atomic<uint64_t> generation{0};
 RegionSettings region;
 lll::IvmeRegion input_region{};
 uint32_t input_w=0,input_h=0,input_source_w=0,input_source_h=0;
 std::vector<uint8_t> input_rgba;
 // All calibration state is protected by control_mutex.
 uint64_t calibration_serial=0, calibration_deadline=0, input_calibration=0;
 std::optional<double> estimated_sigma;
 uint32_t estimate_width=0, estimate_height=0;
 std::string calibration_status="Estimate from a flat, evenly lit area of the source.";
 std::atomic<bool> ready{false};
 std::atomic<bool> wants_frame{false};
 std::atomic<bool> enabled{true};
 std::atomic<bool> hold_last_output{false};
 std::atomic<bool> cuda{false},tiled{false};
 std::atomic<uint32_t> edge{256};
 std::atomic<float> sigma{25.f};
 std::atomic<float> strength{1.f};
 std::atomic<bool> reset_texture{false};
 // Worker produces pixels; render thread consumes them.
 std::mutex result_mutex;
 std::vector<uint8_t> output_rgba;
 uint32_t output_w=0,output_h=0,output_source_w=0,output_source_h=0;
 uint64_t output_generation=0;
 lll::IvmeRegion output_region{};
 uint64_t output_stamp=0;
 bool new_output=false;
 // GPU resources on the graphics thread only.
 gs_texrender_t* capture=nullptr;
 gs_stagesurf_t* stage=nullptr;
 gs_texrender_t* original=nullptr;
 gs_texture_t* output=nullptr;
 gs_effect_t* effect=nullptr;
 uint32_t stage_w=0,stage_h=0;
 bool announced=false;
};
void worker_main(Filter* f){
 lll::OnnxIvmeDenoiser processor;
 std::string loaded_model;
 uint32_t previous_w=0,previous_h=0;
 for(;;){
  std::string path;
  uint64_t generation=0,calibration=0;
  std::vector<uint8_t> rgba;
  uint32_t w=0,h=0,source_w=0,source_h=0;
  lll::IvmeRegion region{};
  bool region_only=false;
  bool load=false,cuda=false,tiled=false;
  float sigma=25.f;
  {
   std::unique_lock lk(f->control_mutex);
   f->cv.wait(lk,[&]{return f->stopping||f->load_required||f->frame_ready;});
   if(f->stopping)return;
   generation=f->generation;cuda=f->cuda;region_only=f->region.enabled;tiled=f->tiled||region_only;sigma=f->sigma;
   if(f->load_required){
    load=true;path=f->wanted_path;
    f->load_required=false;f->frame_ready=false;
   }else{
    rgba=std::move(f->input_rgba);calibration=f->input_calibration;
    w=f->input_w;h=f->input_h;source_w=f->input_source_w;source_h=f->input_source_h;region=f->input_region;
    f->frame_ready=false;
   }
  }
  if(load){
   previous_w=0;previous_h=0;
   const bool ok=!path.empty()&&processor.load(path,cuda);
   loaded_model=ok?path:"";
   {
    std::lock_guard lk(f->control_mutex);
    if(f->generation!=generation){f->load_required=true;continue;}
    f->ready=ok;
    f->wants_frame=ok;
   }
   if(ok)blog(LOG_INFO,"[Sight/Ivme] IVME_BACKEND_20261212 backend=%s",processor.using_cuda()?"cuda":"cpu");
   else blog(LOG_WARNING,"[Sight/Ivme] Checkpoint unavailable: %s",
              processor.last_error().c_str());
   continue;
  }
  if(!processor.ready()||rgba.size()!=size_t(w)*h*4||!w||!h){
   if(f->ready)f->wants_frame=true;
   continue;
  }
  if(calibration){
   const auto estimate=lll::estimate_ivme_sigma(rgba.data(),w,h,region.x,region.y,region.width,region.height);
   std::lock_guard lk(f->control_mutex);
   if(f->generation==generation&&f->calibration_serial==calibration&&
      f->calibration_deadline>=now_ms()){
    f->calibration_deadline=0;
    f->estimate_width=source_w;f->estimate_height=source_h;
    if(estimate&&*estimate>=1.&&*estimate<=80.){
     f->estimated_sigma=estimate;
     f->calibration_status="Approximate processing-frame noise: sigma "+std::to_string(int(std::lround(*estimate)))+
         " (estimate only; current noise level is unchanged).";
    }else if(estimate&&*estimate<1.){
     f->calibration_status="Estimated below the minimum noise level. Current noise level is unchanged.";
    }else{
     f->calibration_status="No reliable estimate. Try an evenly lit, opaque area with little detail.";
    }
   }
  }
  // ONNX Runtime NCHWc's shape-specialized kernels may reject shape changes
  // on the same session. Rebuild only after a *real* capture geometry change.
  const uint32_t model_w=tiled?256:w,model_h=tiled?256:h;
  if(previous_w!=model_w||previous_h!=model_h){
   // Initial session has not processed a frame yet; retain it.
   const bool rebuild=previous_w&&previous_h;
   previous_w=model_w;previous_h=model_h;
   if(rebuild&&(loaded_model.empty()||!processor.load(loaded_model,cuda))){
    blog(LOG_WARNING,"[Sight/Ivme] Could not reset ORT session for new capture geometry: %s",
         processor.last_error().c_str());
    std::lock_guard lk(f->control_mutex);
    if(f->generation==generation){f->ready=false;f->wants_frame=false;f->reset_texture=true;}
    continue;
   }
  }
  std::vector<uint8_t> rgb(size_t(w)*h*3);
  for(size_t i=0;i<size_t(w)*h;++i)
   memcpy(rgb.data()+i*3,rgba.data()+i*4,3);
  std::vector<uint8_t> denoised;
  const auto start=now_ms();
  auto cancelled=[&]{std::lock_guard lk(f->control_mutex);return f->stopping||f->generation!=generation;};
  const bool ok=tiled?processor.denoise_region(rgb.data(),w,h,sigma,denoised,region,cancelled)
                     :processor.denoise(rgb.data(),w,h,sigma,denoised);
  const uint64_t elapsed=now_ms()-start;
  if(!ok){
   std::lock_guard lk(f->control_mutex);
   if(generation==f->generation&&!f->stopping){
    blog(LOG_ERROR,"[Sight/Ivme] Native inference failed: %s",processor.last_error().c_str());
    f->reset_texture=true;f->ready=false;f->wants_frame=false;
    std::lock_guard outlk(f->result_mutex);
    f->new_output=false;f->output_stamp=0;f->output_rgba.clear();
   }
  }else if(denoised.size()==size_t(w)*h*3){
   // Keep the source alpha for the compositor; do not generate or fill alpha.
   std::vector<uint8_t> out(size_t(w)*h*4);
   for(size_t i=0;i<size_t(w)*h;++i){
    memcpy(out.data()+i*4,denoised.data()+i*3,3);
    out[i*4+3]=rgba[i*4+3];
   }
   {
    std::lock_guard lk(f->control_mutex);
    if(generation==f->generation && f->ready){
     std::lock_guard outlk(f->result_mutex);
     f->output_rgba=std::move(out);
     f->output_w=w;f->output_h=h;f->output_source_w=source_w;f->output_source_h=source_h;
     f->output_generation=generation;f->output_region=region;
     f->output_stamp=now_ms();f->new_output=true;
    }
   }
   if(!f->announced){
    blog(LOG_INFO,"[Sight/Ivme] IVME_RESTORATION_20261212 backend=%s tiled=%d roi=%ux%u",cuda?"cuda":"cpu",tiled,region.width,region.height);
    blog(LOG_INFO,"[Sight/Ivme] First REAL native ONNX denoised frame %ux%u (%llu ms)",
         w,h,static_cast<unsigned long long>(elapsed));
    f->announced=true;
   }
  }
  if(f->ready)f->wants_frame=true;
 }
}
const char* get_name(void*){return NAME;}
void* create(obs_data_t* settings,obs_source_t* context){
 auto* f=new Filter;
 f->source=context;
 const char* p=obs_data_get_string(settings,MODEL);
 f->wanted_path=p?p:"";
 f->edge=cap_edge(obs_data_get_int(settings,EDGE));
 f->sigma=float(std::isfinite(obs_data_get_double(settings,SIGMA))?std::clamp(obs_data_get_double(settings,SIGMA),1.,80.):25.);
 f->strength=float(std::isfinite(obs_data_get_double(settings,STRENGTH))?std::clamp(obs_data_get_double(settings,STRENGTH),0.,1.):0.);
 f->enabled=obs_data_get_bool(settings,ENABLED);
 f->hold_last_output=obs_data_get_bool(settings,HOLD);
 f->cuda=obs_data_get_bool(settings,CUDA);f->tiled=obs_data_get_bool(settings,TILED);
 f->region=read_region(settings);
 f->generation=1;
 f->load_required=!f->wanted_path.empty();
 f->worker=std::thread(worker_main,f);
 if(f->load_required)f->cv.notify_one();
 return f;
}
void destroy(void* data){
 auto* f=static_cast<Filter*>(data);
 if(!f)return;
 {
  std::lock_guard lk(f->control_mutex);f->stopping=true;
 }
 f->cv.notify_one();
 if(f->worker.joinable())f->worker.join();
 obs_enter_graphics();
 if(f->capture)gs_texrender_destroy(f->capture);
 if(f->stage)gs_stagesurface_destroy(f->stage);
 if(f->original)gs_texrender_destroy(f->original);
 if(f->output)gs_texture_destroy(f->output);
 if(f->effect)gs_effect_destroy(f->effect);
 obs_leave_graphics();
 delete f;
}
void update(void* data,obs_data_t* settings){
 auto* f=static_cast<Filter*>(data);
 const char* path=obs_data_get_string(settings,MODEL);
 const std::string requested=path?path:"";
 const bool enable=obs_data_get_bool(settings,ENABLED);
 const uint32_t edge=cap_edge(obs_data_get_int(settings,EDGE));
 const float sigma=float(std::isfinite(obs_data_get_double(settings,SIGMA))?std::clamp(obs_data_get_double(settings,SIGMA),1.,80.):25.);
 const float strength=float(std::isfinite(obs_data_get_double(settings,STRENGTH))?std::clamp(obs_data_get_double(settings,STRENGTH),0.,1.):0.);
 const bool cuda=obs_data_get_bool(settings,CUDA),tiled=obs_data_get_bool(settings,TILED);
 const auto region=read_region(settings);
 bool reload=false;
 {
  std::lock_guard lk(f->control_mutex);
  const bool enabled_changed=f->enabled.exchange(enable)!=enable;
  const bool edge_changed=f->edge.exchange(edge)!=edge;
  const bool sigma_changed=f->sigma.exchange(sigma)!=sigma;
  const bool backend_changed=f->cuda.exchange(cuda)!=cuda;
  const bool tiled_changed=f->tiled.exchange(tiled)!=tiled;
  const bool region_changed=!(f->region==region);f->region=region;
  const bool capture_disabled=f->strength.exchange(strength)>0&&strength<=0;
  f->hold_last_output=obs_data_get_bool(settings,HOLD);
  if(requested!=f->wanted_path||backend_changed||(enable&&enabled_changed&&!f->ready)){
   f->wanted_path=requested;f->load_required=true;reload=true;f->ready=false;
  }
  if(reload||enabled_changed||edge_changed||sigma_changed||tiled_changed||region_changed||capture_disabled){
   ++f->calibration_serial;f->calibration_deadline=0;f->estimated_sigma.reset();
   f->calibration_status="Estimate from a flat, evenly lit area of the source.";
  }
  if(reload||enabled_changed||edge_changed||sigma_changed||tiled_changed||region_changed){
   ++f->generation;f->frame_ready=false;
   f->wants_frame=f->ready.load();
   f->reset_texture=true;
   std::lock_guard outlk(f->result_mutex);
   f->new_output=false;f->output_rgba.clear();f->output_stamp=0;
  }
 }
 if(reload)f->cv.notify_one();
}
std::string legacy_model(){
 const char* home=std::getenv("HOME");
 const char* xdg=std::getenv("XDG_CONFIG_HOME");
 if(xdg&&*xdg)return (std::filesystem::path(xdg)/"obs-studio/plugins/sight-ivme-denoise/models/ivme-v1.onnx").string();
 return home?(std::filesystem::path(home)/".config/obs-studio/plugins/sight-ivme-denoise/models/ivme-v1.onnx").string():"";
}
std::string model_directory(){
#ifdef SIGHT_INTEGRATED_IVME
 if(auto configured=sight_preferences::directory();!configured.empty())return configured;
 std::unique_ptr<char,decltype(&bfree)> path(obs_module_config_path("models"),bfree);
 if(path&&std::filesystem::path(path.get()).is_absolute())return path.get();
 std::unique_ptr<char,decltype(&bfree)> fallback(os_get_config_path_ptr("obs-studio/plugin_config/live-latent-lab-sight/models"),bfree);
 return fallback?fallback.get():"";
#else
 return std::filesystem::path(legacy_model()).parent_path().string();
#endif
}
void defaults(obs_data_t* d){
 // Preserve existing saved model paths, and prefer persistent model storage
 // for new integrated filters. No downloads or migration on the render thread.
 const auto dir=model_directory();
 std::string default_model=dir.empty()?"":(std::filesystem::path(dir)/"ivme-v1.onnx").string();
 std::error_code ec;
 if(!std::filesystem::is_regular_file(default_model,ec)){
  auto old=legacy_model();ec.clear();
  if(std::filesystem::is_regular_file(old,ec))default_model=std::move(old);
 }
 obs_data_set_default_string(d,MODEL,default_model.c_str());
 obs_data_set_default_int(d,EDGE,256);
 obs_data_set_default_double(d,SIGMA,25.);
 obs_data_set_default_double(d,STRENGTH,1.);
 obs_data_set_default_bool(d,ENABLED,true);
 obs_data_set_default_bool(d,HOLD,false);
 obs_data_set_default_bool(d,CUDA,false);
 obs_data_set_default_bool(d,TILED,false);
 obs_data_set_default_bool(d,"region_enabled",false);
 obs_data_set_default_double(d,"region_x",.25);
 obs_data_set_default_double(d,"region_y",.25);
 obs_data_set_default_double(d,"region_width",.5);
 obs_data_set_default_double(d,"region_height",.5);
}
bool calibration_refresh(obs_properties_t* p,obs_property_t*,void* data){
 auto* f=static_cast<Filter*>(data);
 auto* target=obs_filter_get_target(f->source);
 const auto width=target?obs_source_get_base_width(target):0;
 const auto height=target?obs_source_get_base_height(target):0;
 std::string status;
 bool can_apply=false;
 {
  std::lock_guard lk(f->control_mutex);
  if(f->calibration_deadline&&f->calibration_deadline<now_ms()){
   ++f->calibration_serial;f->calibration_deadline=0;
   f->calibration_status="No frame received in 5 seconds. Make this source visible and try again.";
  }
  if(f->estimated_sigma&&(width!=f->estimate_width||height!=f->estimate_height)){
   f->estimated_sigma.reset();
   f->calibration_status="Source dimensions changed; estimate again.";
  }
  status=f->calibration_status;
  can_apply=f->estimated_sigma.has_value();
 }
 obs_property_set_description(obs_properties_get(p,"sigma_calibration_status"),status.c_str());
 obs_property_set_enabled(obs_properties_get(p,"sigma_calibration_apply"),can_apply);
 return true;
}
bool calibration_start(obs_properties_t* p,obs_property_t*,void* data){
 auto* f=static_cast<Filter*>(data);
 {
  std::lock_guard lk(f->control_mutex);
  ++f->calibration_serial;f->estimated_sigma.reset();f->calibration_deadline=0;
  if(!f->enabled||!f->ready||f->strength<=0||!obs_source_enabled(f->source)){
   f->calibration_status="Enable denoising with a loaded model and a nonzero mix before estimating.";
  }else{
   f->calibration_deadline=now_ms()+5000;
   f->calibration_status="Waiting for the next frame. Select Check estimate to see the result.";
  }
 }
 return calibration_refresh(p,nullptr,data);
}
bool calibration_apply(obs_properties_t* p,obs_property_t*,void* data){
 auto* f=static_cast<Filter*>(data);
 auto* target=obs_filter_get_target(f->source);
 const auto width=target?obs_source_get_base_width(target):0;
 const auto height=target?obs_source_get_base_height(target):0;
 std::optional<double> estimate;
 {
  std::lock_guard lk(f->control_mutex);
  if(width==f->estimate_width&&height==f->estimate_height&&obs_source_enabled(f->source)){
   estimate=f->estimated_sigma;
   if(estimate){
    f->estimated_sigma.reset();
    f->calibration_status="Applied the estimate to Noise level (sigma).";
   }
  }
 }
 if(estimate){
  auto* settings=obs_source_get_settings(f->source);
  obs_data_set_double(settings,SIGMA,std::round(*estimate));
  obs_source_update(f->source,nullptr);
  obs_data_release(settings);
 }
 return calibration_refresh(p,nullptr,data);
}
obs_properties_t* properties(void* data){
 auto* p=obs_properties_create();
 obs_properties_add_bool(p,ENABLED,"Enable denoising");
 auto* cuda=obs_properties_add_bool(p,CUDA,"CUDA inference (requires CUDA-enabled local ONNX Runtime)");
 obs_property_set_long_description(cuda,"Explicit GPU request. No automatic switch to CPU if the CUDA provider cannot initialize. CPU shape operations may remain.");
 auto* tiled=obs_properties_add_bool(p,TILED,"Tiled restoration (256px windows)");
 obs_property_set_long_description(tiled,"Processes 192px cores with 32px context on each edge. Allows native frames up to 1920x1080 or equivalent pixel budget. Slower than single-pass; may show seams on some inputs.");
 auto* group=obs_properties_create();
 auto* region=obs_properties_add_bool(group,"region_enabled","Restore selected region only");
 obs_property_set_long_description(region,"Runs only tiles intersecting the selected rectangle. Outside pixels remain live and unchanged even in hold mode. Coordinates are normalized top-left and size; the rectangle is clipped to the frame.");
 obs_properties_add_float_slider(group,"region_x","Left",0.,.99,.01);
 obs_properties_add_float_slider(group,"region_y","Top",0.,.99,.01);
 obs_properties_add_float_slider(group,"region_width","Width",.01,1.,.01);
 obs_properties_add_float_slider(group,"region_height","Height",.01,1.,.01);
 obs_properties_add_group(p,"restoration_region","Restoration region",OBS_GROUP_NORMAL,group);
 obs_properties_add_bool(p,HOLD,"Hold last processed frame (stop-motion; opt-in)");
 const auto folder=model_directory();
 obs_properties_add_path(p,MODEL,"Ivme ONNX model",OBS_PATH_FILE,
                         "ONNX model (*.onnx)",folder.empty()?nullptr:folder.c_str());
 auto* edge=obs_properties_add_list(p,EDGE,"Processing resolution (max edge)",
                                   OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
 obs_property_list_add_int(edge,"Native source (1MP direct / 1080p tiled budget)",0);
 for(auto value:{128,192,256,384,512,640,768,1024,1280})
  obs_property_list_add_int(edge,std::to_string(value).c_str(),value);
 obs_property_list_add_int(edge,"1920 (tiled / region only)",1920);
 obs_properties_add_float_slider(p,SIGMA,"Noise level (sigma)",1,80,1);
 if(data){
  auto* label=obs_properties_add_text(p,"sigma_calibration_status","",OBS_TEXT_INFO);
  obs_property_text_set_info_word_wrap(label,true);
  auto* start=obs_properties_add_button2(p,"sigma_calibration_start","Estimate noise from next frame",calibration_start,data);
  obs_property_set_long_description(start,"Uses the current processing resolution and selected restoration region. Point the camera at a flat, evenly lit area. This approximation does not change the manual noise level.");
  obs_properties_add_button2(p,"sigma_calibration_refresh","Check estimate",calibration_refresh,data);
  obs_properties_add_button2(p,"sigma_calibration_apply","Use estimate",calibration_apply,data);
  calibration_refresh(p,nullptr,data);
 }
 obs_properties_add_float_slider(p,STRENGTH,"Mix with original",0,1,.01);
 return p;
}
bool draw_target(Filter* f,obs_source_t* target,gs_texrender_t* renderer,
                 uint32_t source_w,uint32_t source_h,uint32_t render_w,uint32_t render_h){
 if(!renderer)return false;
 gs_texrender_reset(renderer);
 if(!gs_texrender_begin(renderer,render_w,render_h))return false;
 gs_projection_push();gs_matrix_push();gs_matrix_identity();
 gs_ortho(0,float(source_w),0,float(source_h),-100,100);
 auto* effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
 if(effect)while(gs_effect_loop(effect,"Draw"))obs_source_video_render(target);
 gs_matrix_pop();gs_projection_pop();
 gs_texrender_end(renderer);
 return gs_texrender_get_texture(renderer)!=nullptr;
}
void render(void* data,gs_effect_t*){
 auto* f=static_cast<Filter*>(data);
 auto* target=obs_filter_get_target(f->source);
 if(!target || !obs_filter_get_parent(f->source)){
  obs_source_skip_video_filter(f->source);return;
 }
 uint32_t width=obs_source_get_base_width(target);
 uint32_t height=obs_source_get_base_height(target);
 if(!width||!height||!f->enabled||!f->ready||f->strength<=0){
  obs_source_skip_video_filter(f->source);return;
 }
 if(f->reset_texture.exchange(false)&&f->output){
  gs_texture_destroy(f->output);f->output=nullptr;
 }
 if(!f->effect){
  char* path=obs_module_file("sight-ivme-denoise.effect");
  if(path){
   char* error=nullptr;
   f->effect=gs_effect_create_from_file(path,&error);
   if(error){blog(LOG_ERROR,"[Sight/Ivme] Shader: %s",error);bfree(error);}
   bfree(path);
  }
  if(!f->effect){obs_source_skip_video_filter(f->source);return;}
 }
 uint64_t generation, calibration;
 uint32_t edge;
 RegionSettings region;
 bool tiled;
 {
  std::unique_lock lk(f->control_mutex,std::try_to_lock);
  if(!lk){obs_source_skip_video_filter(f->source);return;}
  generation=f->generation;calibration=f->calibration_deadline>=now_ms()?f->calibration_serial:0;edge=f->edge;region=f->region;tiled=f->tiled||region.enabled;
 }
 const auto [w,h]=size_for(width,height,edge,tiled);
 if(!w||!h){obs_source_skip_video_filter(f->source);return;}
 const auto requested_region=pixels_for(region,w,h);
 if(f->wants_frame.exchange(false)){
  bool submitted=false;
  if(!f->capture)f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
  if(!f->stage||f->stage_w!=w||f->stage_h!=h){
   if(f->stage)gs_stagesurface_destroy(f->stage);
   f->stage=gs_stagesurface_create(w,h,GS_RGBA);
   f->stage_w=w;f->stage_h=h;
   // No old-resolution result can be composited on a resized source.
   if(f->output){gs_texture_destroy(f->output);f->output=nullptr;}
  }
  if(f->capture&&f->stage&&draw_target(f,target,f->capture,width,height,w,h)){
   auto* texture=gs_texrender_get_texture(f->capture);
   gs_stage_texture(f->stage,texture);
   uint8_t* pixels=nullptr;uint32_t pitch=0;
   if(gs_stagesurface_map(f->stage,&pixels,&pitch)){
    if(pitch>=w*4){
     std::vector<uint8_t> frame(size_t(w)*h*4);
     for(size_t y=0;y<h;++y)
      memcpy(frame.data()+y*w*4,pixels+y*pitch,w*4);
     std::unique_lock lk(f->control_mutex,std::try_to_lock);
     if(lk&&f->generation==generation&&f->ready&&!f->load_required){
      f->input_rgba=std::move(frame);f->input_w=w;f->input_h=h;
      f->input_source_w=width;f->input_source_h=height;f->input_region=requested_region;
      f->input_calibration=calibration==f->calibration_serial?calibration:0;
      f->frame_ready=true;submitted=true;f->cv.notify_one();
     }
    }
    gs_stagesurface_unmap(f->stage);
   }
  }
  if(!submitted&&f->ready)f->wants_frame=true;
 }
 lll::IvmeRegion restored_region{};
 {
  std::unique_lock lk(f->result_mutex,std::try_to_lock);
  if(!lk){obs_source_skip_video_filter(f->source);return;}
  if(f->output_generation!=generation||f->output_source_w!=width||f->output_source_h!=height||
     w!=f->output_w||h!=f->output_h){obs_source_skip_video_filter(f->source);return;}
  restored_region=f->output_region;
  if(f->new_output){
   if(!f->output||gs_texture_get_width(f->output)!=f->output_w||
      gs_texture_get_height(f->output)!=f->output_h){
    if(f->output)gs_texture_destroy(f->output);
    f->output=gs_texture_create(f->output_w,f->output_h,GS_RGBA,1,nullptr,GS_DYNAMIC);
   }
   if(f->output&&!f->output_rgba.empty())
    gs_texture_set_image(f->output,f->output_rgba.data(),f->output_w*4,false);
   f->new_output=false;
  }
  // Opt-in stop-motion: a slow inference result remains visible until the
  // next succeeds. Invalid model, disabled filter or changed geometry still
  // fail open. The default keeps the previous freshness timeout.
  if((!f->hold_last_output && now_ms()-f->output_stamp>MAX_AGE_MS)||
     w!=f->output_w||h!=f->output_h){
   obs_source_skip_video_filter(f->source);return;
  }
 }
 if(!f->output||f->generation!=generation){obs_source_skip_video_filter(f->source);return;}
 if(!f->original)f->original=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
 if(!draw_target(f,target,f->original,width,height,width,height)){
  obs_source_skip_video_filter(f->source);return;
 }
 auto* source_tex=gs_texrender_get_texture(f->original);
 auto* orig=gs_effect_get_param_by_name(f->effect,"original_frame");
 auto* clean=gs_effect_get_param_by_name(f->effect,"denoised_frame");
 auto* blend=gs_effect_get_param_by_name(f->effect,"mix_amount");
 auto* bounds=gs_effect_get_param_by_name(f->effect,"region_bounds");
 auto* region_active=gs_effect_get_param_by_name(f->effect,"region_active");
 if(!source_tex||!orig||!clean||!blend||!bounds||!region_active||f->generation!=generation){obs_source_skip_video_filter(f->source);return;}
 gs_effect_set_texture(orig,source_tex);
 gs_effect_set_texture(clean,f->output);
 gs_effect_set_float(blend,f->strength);
 vec4 rectangle;
 vec4_set(&rectangle,float(restored_region.x)/w,float(restored_region.y)/h,
          float(restored_region.x+restored_region.width)/w,float(restored_region.y+restored_region.height)/h);
 gs_effect_set_vec4(bounds,&rectangle);
 gs_effect_set_bool(region_active,region.enabled);
 while(gs_effect_loop(f->effect,"Draw"))
  gs_draw_sprite(source_tex,0,width,height);
}
}
obs_source_info sight_ivme_denoise_filter_info={
 .id="lll.sight.ivme_denoise_filter",
 .type=OBS_SOURCE_TYPE_FILTER,
 .output_flags=OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
 .get_name=get_name,.create=create,.destroy=destroy,
 .get_defaults=defaults,.get_properties=properties,
 .update=update,.video_render=render
};
