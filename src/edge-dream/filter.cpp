#include "common/worker-model-health.hpp"
#include <obs-module.h>
#include <graphics/graphics.h>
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
#include "ipc.hpp"
#include <sys/socket.h>

namespace {
constexpr auto NAME="lll.sight GAN Edge Dream (Experimental)";
constexpr auto MODEL="model_path";
constexpr auto EDGE="capture_edge";
constexpr auto THRESHOLD="edge_threshold";
constexpr auto MODE="input_mode";
constexpr auto STRENGTH="blend_strength";
constexpr auto ENABLED="effect_enabled";
constexpr uint64_t MAX_AGE_MS=1000;
uint64_t now_ms(){
 return std::chrono::duration_cast<std::chrono::milliseconds>(
   std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint32_t cap_edge(int64_t e){
 // 0 means capture at the source's actual pixel dimensions.
 switch(e){
 case 0:case 128:case 192:case 256:case 384:case 512:
 case 768:case 1024:case 1536:case 1920:case 2560:case 3840:
  return uint32_t(e);
 default:return 256;
 }
}
std::pair<uint32_t,uint32_t> size_for(uint32_t w,uint32_t h,uint32_t requested_edge){
 if(!w||!h)return {0,0};
 // Unsupported native dimensions must never be submitted to the worker.
 if(requested_edge==0){
  if(!sight_sketch::valid_frame_size(w,h))
   return {0,0};
  return {w,h};
 }
 const uint32_t large=std::max(w,h);
 // Capturing beyond physical source resolution only wastes transfer memory.
 const uint32_t effective=std::min(large,requested_edge);
 auto align=[&](uint32_t v){
  uint32_t raw=uint32_t((uint64_t(v)*effective+large/2)/large);
  return std::max(sight_sketch::min_frame_edge,(raw+2u)/4u*4u);
 };
 const uint32_t out_w=align(w),out_h=align(h);
 if(!sight_sketch::valid_frame_size(out_w,out_h))return {0,0};
 return {out_w,out_h};
}
struct Filter {
 obs_source_t* source=nullptr;
 std::mutex control_mutex;
 std::condition_variable cv;
 std::thread worker;
 bool stopping=false, load_required=false, frame_ready=false;
 std::string wanted_path;
 sight_worker_health::Issue issue=sight_worker_health::Issue::None; // guarded by control_mutex
 uint64_t generation=0;
 uint32_t input_w=0,input_h=0;
 std::vector<uint8_t> input_rgba;
 std::atomic<bool> ready{false};
 std::atomic<bool> wants_frame{false};
 std::atomic<bool> enabled{true};
 std::atomic<uint32_t> edge{256};
 std::atomic<uint32_t> threshold{100};
 std::atomic<uint32_t> mode{0};
 std::atomic<int> child_fd{-1};
 std::atomic<float> strength{1.f};
 std::atomic<bool> reset_texture{false};
 // Worker produces pixels; render thread consumes them.
 std::mutex result_mutex;
 std::vector<uint8_t> output_rgba;
 uint32_t output_w=0,output_h=0;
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
std::string worker_binary_path(){
 std::unique_ptr<char,decltype(&bfree)> path(obs_module_file("edge-dream/run-worker"),bfree);
 return path?path.get():"";
}
void worker_main(Filter* f){
 sight_sketch::WorkerProcess process(&f->child_fd);
 const auto worker=worker_binary_path();
 for(;;){
  bool load=false;
  std::string path;
  uint64_t generation=0;
  std::vector<uint8_t> rgba;
  uint32_t w=0,h=0;
  {
   std::unique_lock lk(f->control_mutex);
   f->cv.wait(lk,[&]{return f->stopping||f->load_required||f->frame_ready;});
   if(f->stopping)return;
   generation=f->generation;
   if(f->load_required){
    load=true;path=f->wanted_path;
    f->load_required=false;f->frame_ready=false;
   }else{
    rgba=std::move(f->input_rgba);w=f->input_w;h=f->input_h;
    f->frame_ready=false;
   }
  }
  if(load){
   auto issue=path.empty()?sight_worker_health::Issue::None:sight_worker_health::before_start(worker,path);
   bool ok=false;
   if(!path.empty()&&issue==sight_worker_health::Issue::None)
    ok=process.start(worker,path); // start() retires any previous worker first.
   else
    process.stop();
   if(!path.empty()&&!ok&&issue==sight_worker_health::Issue::None)
    issue=sight_worker_health::Issue::StartFailed;
   {
    std::lock_guard lk(f->control_mutex);
    if(f->wanted_path!=path||f->load_required)continue;
    f->issue=issue;
    f->ready=ok;f->wants_frame=ok;
   }
   if(ok)blog(LOG_INFO,"[Sight/EdgeDream] Loaded local TorchScript sketch-to-image model in isolated CUDA worker");
   else blog(LOG_WARNING,"[Sight/EdgeDream] Local worker unavailable: original video retained");
   continue;
  }
  if(rgba.size()!=size_t(w)*h*4||!w||!h){
   if(f->ready)f->wants_frame=true;
   continue;
  }
  auto start=now_ms();
  std::vector<uint8_t> colored;
  if(!process.generate(rgba,w,h,f->mode.load(),f->threshold.load(),colored)){
   blog(LOG_WARNING,"[Sight/EdgeDream] Worker exited or failed; source passthrough");
   {std::lock_guard lock(f->control_mutex);
    if(!f->load_required)f->issue=sight_worker_health::Issue::FrameFailed;
    f->ready=false;f->wants_frame=false;
   }
   process.stop();
   continue;
  }
  if(colored.size()==rgba.size()){
   {
    std::lock_guard lk(f->control_mutex);
    if(f->generation==generation&&f->ready){
     std::lock_guard outlk(f->result_mutex);
     f->output_rgba=std::move(colored);
     f->output_w=w;f->output_h=h;
     f->output_stamp=now_ms();f->new_output=true;
    }
   }
   if(!f->announced){
    blog(LOG_INFO,"[Sight/EdgeDream] First REAL CUDA sketch-generated frame %ux%u (%llu ms)",
      w,h,static_cast<unsigned long long>(now_ms()-start));
    f->announced=true;
   }
  }
  if(f->ready)f->wants_frame=true;
 }
}
sight_worker_health::Snapshot read_health(Filter*f){
 std::lock_guard lock(f->control_mutex);
 std::lock_guard result(f->result_mutex);
 const auto issue=f->effect?f->issue:sight_worker_health::Issue::MissingShader;
 return {f->wanted_path,"Local CUDA sketch worker",issue,f->enabled,f->ready,now_ms(),f->output_stamp,MAX_AGE_MS};
}
const char* get_name(void*){return NAME;}
void* create(obs_data_t* settings,obs_source_t* context){
 auto* f=new Filter;
 f->source=context;
 std::unique_ptr<char,decltype(&bfree)> shader(obs_module_file("edge-dream/sketch.effect"),bfree);
 if(shader){
  char* error=nullptr;
  obs_enter_graphics();
  f->effect=gs_effect_create_from_file(shader.get(),&error);
  obs_leave_graphics();
  if(error){blog(LOG_ERROR,"[Sight/EdgeDream] Shader: %s",error);bfree(error);}
 }
 const char* p=obs_data_get_string(settings,MODEL);
 f->wanted_path=p?p:"";
 f->edge=cap_edge(obs_data_get_int(settings,EDGE));
 f->threshold=uint32_t(std::clamp(obs_data_get_int(settings,THRESHOLD),0LL,255LL));
 f->mode=uint32_t(std::clamp(obs_data_get_int(settings,MODE),0LL,1LL));
 f->strength=float(std::clamp(obs_data_get_double(settings,STRENGTH),0.,1.));
 f->enabled=obs_data_get_bool(settings,ENABLED);
 f->generation=1;
 f->load_required=!f->wanted_path.empty();
 auto*proc=obs_source_get_proc_handler(context);
 proc_handler_add(proc,sight_worker_health::signature,[](void*d,calldata_t*out){
  sight_worker_health::write(read_health(static_cast<Filter*>(d)),out);
 },f);
 // The worker checks its initial load predicate before waiting; no wake is needed.
 f->worker=std::thread(worker_main,f);
 return f;
}
void destroy(void* data){
 auto* f=static_cast<Filter*>(data);
 if(!f)return;
 {
  std::lock_guard lk(f->control_mutex);f->stopping=true;
 }
 f->cv.notify_one();
 const int fd=f->child_fd.load();
 if(fd>=0)shutdown(fd,SHUT_RDWR);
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
 const std::string path=obs_data_get_string(settings,MODEL);
 const bool enabled=obs_data_get_bool(settings,ENABLED);
 const auto edge=cap_edge(obs_data_get_int(settings,EDGE));
 const auto threshold=uint32_t(std::clamp(obs_data_get_int(settings,THRESHOLD),0LL,255LL));
 const auto mode=uint32_t(std::clamp(obs_data_get_int(settings,MODE),0LL,1LL));
 const auto blend=float(std::clamp(obs_data_get_double(settings,STRENGTH),0.,1.));
 const bool resolution_changed=f->edge.exchange(edge)!=edge;
 const bool threshold_changed=f->threshold.exchange(threshold)!=threshold;
 const bool mode_changed=f->mode.exchange(mode)!=mode;
 const bool enabled_changed=f->enabled.exchange(enabled)!=enabled;
 const bool config_changed=resolution_changed||threshold_changed||mode_changed||enabled_changed;
 f->strength=blend;
 bool reload=false;
 {
  std::lock_guard lk(f->control_mutex);
  if(path!=f->wanted_path){
   f->wanted_path=path;f->load_required=true;reload=true;f->ready=false;
   f->issue=sight_worker_health::Issue::None;
  }
  if(reload||config_changed){
   ++f->generation;f->frame_ready=false;
   f->wants_frame=f->ready.load();
   f->reset_texture=true;
   std::lock_guard outlk(f->result_mutex);
   f->new_output=false;f->output_rgba.clear();f->output_stamp=0;
  }
 }
 if(reload)f->cv.notify_one();
}
void defaults(obs_data_t* d){
 std::unique_ptr<char,decltype(&bfree)> path(obs_module_config_path("models/edge-dream-generator.pt"),bfree);
 obs_data_set_default_string(d,MODEL,path?path.get():"");
 obs_data_set_default_int(d,EDGE,256);
 obs_data_set_default_int(d,THRESHOLD,100);
 obs_data_set_default_int(d,MODE,0);
 obs_data_set_default_double(d,STRENGTH,1.);
 obs_data_set_default_bool(d,ENABLED,true);
}
obs_properties_t* properties(void* data){
 auto* p=obs_properties_create();
 sight_worker_health::add<Filter,read_health>(p,static_cast<Filter*>(data));
 obs_properties_add_bool(p,ENABLED,"Enable GAN Edge Dream");
 obs_properties_add_path(p,MODEL,"GAN sketch generator checkpoint",OBS_PATH_FILE,
                         "PyTorch checkpoint (*.pt)",nullptr);
 auto* input=obs_properties_add_list(p,MODE,"Generator input",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
 obs_property_list_add_int(input,"Camera edges",0);
 obs_property_list_add_int(input,"Original source as sketch",1);
 auto* edge=obs_properties_add_list(p,EDGE,"Processing resolution (max edge)",
                                   OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
 obs_property_list_add_int(edge,"Native source resolution (no 512 cap)",0);
 for(auto value:{128,192,256,384,512,768,1024,1536,1920,2560,3840})
  obs_property_list_add_int(edge,std::to_string(value).c_str(),value);
 obs_properties_add_int_slider(p,THRESHOLD,"Edge detection threshold",0,255,5);
 obs_properties_add_float_slider(p,STRENGTH,"Generated-image strength",0,1,.01);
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
 if(!width||!height||!f->effect||!f->enabled||!f->ready||f->strength<=0){
  obs_source_skip_video_filter(f->source);return;
 }
 if(f->reset_texture.exchange(false)&&f->output){
  gs_texture_destroy(f->output);f->output=nullptr;
 }
 const auto [w,h]=size_for(width,height,f->edge);
 if(!w||!h){
  // Do not submit dimensions outside the worker contract.
  obs_source_skip_video_filter(f->source);return;
 }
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
     std::lock_guard lk(f->control_mutex);
     if(f->ready&&!f->load_required){
      f->input_rgba=std::move(frame);f->input_w=w;f->input_h=h;
      f->frame_ready=true;submitted=true;f->cv.notify_one();
     }
    }
    gs_stagesurface_unmap(f->stage);
   }
  }
  if(!submitted&&f->ready)f->wants_frame=true;
 }
 {
  std::lock_guard lk(f->result_mutex);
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
  if(now_ms()-f->output_stamp>MAX_AGE_MS||w!=f->output_w||h!=f->output_h){
   obs_source_skip_video_filter(f->source);return;
  }
 }
 if(!f->output){obs_source_skip_video_filter(f->source);return;}
 if(!f->original)f->original=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
 if(!draw_target(f,target,f->original,width,height,width,height)){
  obs_source_skip_video_filter(f->source);return;
 }
 auto* source_tex=gs_texrender_get_texture(f->original);
 auto* orig=gs_effect_get_param_by_name(f->effect,"original_frame");
 auto* clean=gs_effect_get_param_by_name(f->effect,"colored_frame");
 auto* blend=gs_effect_get_param_by_name(f->effect,"mix_amount");
 if(!source_tex||!orig||!clean||!blend){obs_source_skip_video_filter(f->source);return;}
 gs_effect_set_texture(orig,source_tex);
 gs_effect_set_texture(clean,f->output);
 gs_effect_set_float(blend,f->strength);
 while(gs_effect_loop(f->effect,"Draw"))
  gs_draw_sprite(source_tex,0,width,height);
}
}
obs_source_info sight_gan_edge_dream_filter_info={
 .id="lll.sight.gan_edge_dream_filter",
 .type=OBS_SOURCE_TYPE_FILTER,
 .output_flags=OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
 .get_name=get_name,.create=create,.destroy=destroy,
 .get_defaults=defaults,.get_properties=properties,
 .update=update,.video_render=render
};
