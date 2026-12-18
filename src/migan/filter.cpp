#include <obs-module.h>
#include <graphics/graphics.h>
#include "ipc.hpp"
#include <sys/socket.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr const char* TITLE="lll.sight Object Removal (MI-GAN)";
constexpr const char* MODEL="model_path";
constexpr const char* ENABLED="effect_enabled";
constexpr const char* MIX="blend_strength";
constexpr const char* RX="region_x";
constexpr const char* RY="region_y";
constexpr const char* RW="region_width";
constexpr const char* RH="region_height";
constexpr int RES=512;
constexpr uint64_t MAX_AGE_MS=700;
uint64_t now_ms() {
 return std::chrono::duration_cast<std::chrono::milliseconds>(
   std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Rect {
 int x=0,y=0,w=0,h=0;
 bool operator==(const Rect&) const = default;
};
struct Region {
 int source_w=0,source_h=0;
 int square_x=0,square_y=0,side=0;
 Rect object{};
 bool operator==(const Region&) const = default;
 bool valid() const {return side>0&&object.w>0&&object.h>0;}
};
Region make_region(uint32_t source_w,uint32_t source_h,
                   int rx,int ry,int rw,int rh) {
 Region r;
 if(!source_w||!source_h||source_w>8192||source_h>8192)return r;
 r.source_w=int(source_w);r.source_h=int(source_h);
 const auto convert=[](int fraction,int dimension) {
  return int(std::round(std::clamp(fraction,0,100)*dimension/100.0));
 };
 r.object.x=convert(rx,r.source_w);
 r.object.y=convert(ry,r.source_h);
 r.object.w=std::min(convert(rw,r.source_w),r.source_w-r.object.x);
 r.object.h=std::min(convert(rh,r.source_h),r.source_h-r.object.y);
 if(r.object.w<3||r.object.h<3)return {};
 const int shortest=std::min(r.source_w,r.source_h);
 const int diameter=std::max(r.object.w,r.object.h);
 if(diameter>shortest)return {}; // preserve aspect, never stretch panoramic images
 r.side=std::min(shortest,std::max(64,diameter*2));
 r.square_x=std::clamp(r.object.x+r.object.w/2-r.side/2,0,r.source_w-r.side);
 r.square_y=std::clamp(r.object.y+r.object.h/2-r.side/2,0,r.source_h-r.side);
 if(r.square_x>r.object.x||r.square_y>r.object.y||
    r.square_x+r.side<r.object.x+r.object.w||
    r.square_y+r.side<r.object.y+r.object.h)
  return {};
 return r;
}
std::vector<uint8_t> make_mask(const Region& r) {
 std::vector<uint8_t> mask(RES*RES,0);
 if(!r.valid())return mask;
 for(int y=0;y<RES;y++){
  const double srcy=r.square_y+(y+0.5)*r.side/RES;
  for(int x=0;x<RES;x++){
   const double srcx=r.square_x+(x+0.5)*r.side/RES;
   mask[size_t(y)*RES+x] =
    (srcx>=r.object.x&&srcx<r.object.x+r.object.w &&
     srcy>=r.object.y&&srcy<r.object.y+r.object.h)?255:0;
  }
 }
 return mask;
}
struct Filter {
 obs_source_t* source=nullptr;
 std::mutex control_mutex;
 std::condition_variable cv;
 std::thread worker;
 std::string wanted_path;
 bool stopping=false,load_required=false,frame_ready=false;
 uint64_t generation=1;
 Region region{};
 Region pending_region{};
 std::vector<uint8_t> frame;
 std::atomic<bool> ready{false},wants_frame{false},enabled{true},reset_texture{false};
 std::atomic<int> child_fd{-1};
 std::atomic<int> rx{40},ry{20},rw{20},rh{50};
 std::atomic<float> mix{1.f};
 std::mutex result_mutex;
 Region output_region{};
 std::vector<uint8_t> pixels;
 uint64_t output_stamp=0;
 bool new_output=false,announced=false;
 gs_texrender_t* capture=nullptr;
 gs_stagesurf_t* stage=nullptr;
 gs_texrender_t* original=nullptr;
 gs_texture_t* output=nullptr;
 gs_effect_t* effect=nullptr;
};
std::string worker_binary_path(){
 std::unique_ptr<char,decltype(&bfree)> path(obs_module_file("migan/runtime/sight-migan-worker"),bfree);
 return path?path.get():"";
}
void worker_main(Filter* f) {
 sight_migan::WorkerProcess process(&f->child_fd);
 const std::string worker=worker_binary_path();
 for(;;) {
  bool reload=false;
  std::string path;
  Region region{};
  std::vector<uint8_t> frame;
  uint64_t generation=0;
  {
   std::unique_lock lk(f->control_mutex);
   f->cv.wait(lk,[&]{return f->stopping||f->load_required||f->frame_ready;});
   if(f->stopping)return;
   generation=f->generation;
   if(f->load_required) {
    reload=true;path=f->wanted_path;f->load_required=false;f->frame_ready=false;
   } else {
    region=f->pending_region;
    frame=std::move(f->frame);f->frame_ready=false;
   }
  }
  if(reload){
   bool loaded=!path.empty()&&process.start(worker,path);
   {
    std::lock_guard lk(f->control_mutex);
    if(f->generation!=generation)continue;
    f->ready=loaded;
    f->wants_frame=loaded;
   }
   if(loaded)blog(LOG_INFO,"[Sight/MI-GAN] Resident subprocess loaded GGUF on Vulkan");
   else blog(LOG_WARNING,"[Sight/MI-GAN] Model worker unavailable; original video preserved");
   continue;
  }
  if(!region.valid() || frame.size()!=sight_migan::rgba_bytes) {
   if(f->ready)f->wants_frame=true;
   continue;
  }
  const auto start=now_ms();
  auto mask=make_mask(region);
  std::vector<uint8_t> output;
  if(!process.inpaint(frame,mask,output)){
   blog(LOG_WARNING,"[Sight/MI-GAN] Worker exited or timed out; preserving source video");
   f->ready=false;
   f->wants_frame=false;
   process.stop();
   continue;
  }
  {
   std::lock_guard lk(f->control_mutex);
   if(f->generation==generation&&f->ready) {
    std::lock_guard resultlk(f->result_mutex);
    f->pixels=std::move(output);
    f->output_region=region;
    f->output_stamp=now_ms();
    f->new_output=true;
   }
  }
  if(!f->announced){
   blog(LOG_INFO,"[Sight/MI-GAN] First REAL subprocess Vulkan frame %llu ms",
        static_cast<unsigned long long>(now_ms()-start));
   f->announced=true;
  }
  if(f->ready)f->wants_frame=true;
 }
}
const char* get_name(void*){return TITLE;}
void* create(obs_data_t* d,obs_source_t* source){
 auto* f=new Filter;
 f->source=source;
 std::unique_ptr<char,decltype(&bfree)> shader(obs_module_file("migan/inpaint.effect"),bfree);
 if(shader){
  char* err=nullptr;
  obs_enter_graphics();
  f->effect=gs_effect_create_from_file(shader.get(),&err);
  obs_leave_graphics();
  if(err){blog(LOG_WARNING,"[Sight/MI-GAN] Shader: %s",err);bfree(err);}
 }
 auto* path=obs_data_get_string(d,MODEL);
 f->wanted_path=path?path:"";
 f->rx=int(obs_data_get_int(d,RX));f->ry=int(obs_data_get_int(d,RY));
 f->rw=int(obs_data_get_int(d,RW));f->rh=int(obs_data_get_int(d,RH));
 f->enabled=obs_data_get_bool(d,ENABLED);
 f->mix=float(std::clamp(obs_data_get_double(d,MIX),0.,1.));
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
 const int child=f->child_fd.load();
 if(child>=0)shutdown(child,SHUT_RDWR);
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
void update(void* data,obs_data_t* d){
 auto* f=static_cast<Filter*>(data);
 std::string path=obs_data_get_string(d,MODEL);
 const int x=int(obs_data_get_int(d,RX)),y=int(obs_data_get_int(d,RY)),
           w=int(obs_data_get_int(d,RW)),h=int(obs_data_get_int(d,RH));
 const bool enabled=obs_data_get_bool(d,ENABLED);
 f->mix=float(std::clamp(obs_data_get_double(d,MIX),0.,1.));
 const bool oldenabled=f->enabled.exchange(enabled);
 const bool xchanged=f->rx.exchange(x)!=x;
 const bool ychanged=f->ry.exchange(y)!=y;
 const bool wchanged=f->rw.exchange(w)!=w;
 const bool hchanged=f->rh.exchange(h)!=h;
 const bool changed=xchanged||ychanged||wchanged||hchanged;
 bool load=false;
 {
  std::lock_guard lk(f->control_mutex);
  if(path!=f->wanted_path){f->wanted_path=path;load=true;}
  if(load||changed||enabled!=oldenabled){
   ++f->generation;f->frame_ready=false;f->reset_texture=true;
   if(load){f->load_required=true;f->ready=false;}
   f->wants_frame=f->ready.load();
   std::lock_guard resultlk(f->result_mutex);
   f->pixels.clear();f->new_output=false;
   f->output_stamp=0;
  }
 }
 if(load)f->cv.notify_one();
}
void defaults(obs_data_t* d){
 std::unique_ptr<char,decltype(&bfree)> path(obs_module_config_path("models/MIGAN-512-places2-F16.gguf"),bfree);
 obs_data_set_default_string(d,MODEL,path?path.get():"");
 obs_data_set_default_bool(d,ENABLED,true);
 obs_data_set_default_double(d,MIX,1.);
 obs_data_set_default_int(d,RX,40);obs_data_set_default_int(d,RY,20);
 obs_data_set_default_int(d,RW,20);obs_data_set_default_int(d,RH,50);
}
obs_properties_t* properties(void*){
 auto* p=obs_properties_create();
 obs_properties_add_bool(p,ENABLED,"Enable object removal");
 obs_properties_add_path(p,MODEL,"MI-GAN GGUF model",OBS_PATH_FILE,
                         "GGUF Model (*.gguf)",nullptr);
 obs_properties_add_int_slider(p,RX,"Mask left (% of frame)",0,99,1);
 obs_properties_add_int_slider(p,RY,"Mask top (% of frame)",0,99,1);
 obs_properties_add_int_slider(p,RW,"Mask width (% of frame)",1,100,1);
 obs_properties_add_int_slider(p,RH,"Mask height (% of frame)",1,100,1);
 obs_properties_add_float_slider(p,MIX,"Mix with original",0,1,.01);
 return p;
}
bool draw_target(obs_source_t* target,gs_texrender_t* renderer,
                 const Region& area,uint32_t w,uint32_t h) {
 if(!renderer)return false;
 gs_texrender_reset(renderer);
 if(!gs_texrender_begin(renderer,w,h))return false;
 gs_projection_push();gs_matrix_push();gs_matrix_identity();
 if(area.valid())gs_ortho(float(area.square_x),
                         float(area.square_x+area.side),
                         float(area.square_y),
                         float(area.square_y+area.side),-100,100);
 else gs_ortho(0,float(w),0,float(h),-100,100);
 auto* effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
 if(effect)while(gs_effect_loop(effect,"Draw"))obs_source_video_render(target);
 gs_matrix_pop();gs_projection_pop();
 gs_texrender_end(renderer);
 return gs_texrender_get_texture(renderer)!=nullptr;
}
void render(void* data,gs_effect_t*){
 auto* f=static_cast<Filter*>(data);
 auto* target=obs_filter_get_target(f->source);
 if(!target||!obs_filter_get_parent(f->source)){
  obs_source_skip_video_filter(f->source);return;
 }
 const uint32_t w=obs_source_get_base_width(target);
 const uint32_t h=obs_source_get_base_height(target);
 const auto region=make_region(w,h,f->rx,f->ry,f->rw,f->rh);
 if(!region.valid()||!f->effect||!f->enabled||!f->ready||f->mix<=0){
  obs_source_skip_video_filter(f->source);return;
 }
 if(f->reset_texture.exchange(false)&&f->output){
  gs_texture_destroy(f->output);f->output=nullptr;
 }
 if(!(f->region==region)){
  {
   std::unique_lock lk(f->control_mutex,std::try_to_lock);
   if(!lk){obs_source_skip_video_filter(f->source);return;}
   std::unique_lock outlk(f->result_mutex,std::try_to_lock);
   if(!outlk){lk.unlock();obs_source_skip_video_filter(f->source);return;}
   f->region=region;
   ++f->generation;f->frame_ready=false;
   f->pixels.clear();f->new_output=false;f->output_stamp=0;
  }
  if(f->output){gs_texture_destroy(f->output);f->output=nullptr;}
  f->wants_frame=true;
 }
 if(f->wants_frame.exchange(false)){
  bool submitted=false;
  if(!f->capture)f->capture=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
  if(!f->stage)f->stage=gs_stagesurface_create(RES,RES,GS_RGBA);
  if(f->capture&&f->stage&&draw_target(target,f->capture,region,RES,RES)){
   auto* tex=gs_texrender_get_texture(f->capture);
   gs_stage_texture(f->stage,tex);
   uint8_t* pixels=nullptr;uint32_t pitch=0;
   if(gs_stagesurface_map(f->stage,&pixels,&pitch)){
    if(pitch>=RES*4){
     std::vector<uint8_t> frame(RES*RES*4);
     for(int y=0;y<RES;y++)
      std::memcpy(frame.data()+size_t(y)*RES*4,pixels+size_t(y)*pitch,RES*4);
     {
      std::unique_lock lk(f->control_mutex,std::try_to_lock);
      if(lk&&f->ready&&!f->load_required){
       f->frame=std::move(frame);
       f->pending_region=region;
       f->frame_ready=true;submitted=true;
       f->cv.notify_one();
      }
     }
    }
    gs_stagesurface_unmap(f->stage);
   }
  }
  if(!submitted&&f->ready)f->wants_frame=true;
 }
 std::vector<uint8_t> pixels;
 bool valid=false;
 {
  std::unique_lock lk(f->result_mutex,std::try_to_lock);
  if(lk){
   valid=f->output_region==region&&f->output_stamp!=0&&now_ms()-f->output_stamp<=MAX_AGE_MS;
   if(valid&&f->new_output){pixels=std::move(f->pixels);f->new_output=false;}
  }
 }
 if(!valid){obs_source_skip_video_filter(f->source);return;}
 if(!pixels.empty()){
  if(!f->output)f->output=gs_texture_create(RES,RES,GS_RGBA,1,nullptr,GS_DYNAMIC);
  if(f->output)gs_texture_set_image(f->output,pixels.data(),RES*4,false);
 }
 if(!f->output){obs_source_skip_video_filter(f->source);return;}
 if(!f->original)f->original=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
 if(!draw_target(target,f->original,{},w,h)){
  obs_source_skip_video_filter(f->source);return;
 }
 auto* src=gs_texrender_get_texture(f->original);
 auto* srcp=gs_effect_get_param_by_name(f->effect,"original_frame");
 auto* resultp=gs_effect_get_param_by_name(f->effect,"edited_square");
 auto* roi=gs_effect_get_param_by_name(f->effect,"roi");
 auto* blend=gs_effect_get_param_by_name(f->effect,"mix_amount");
 if(!src||!srcp||!resultp||!roi||!blend){
  obs_source_skip_video_filter(f->source);return;
 }
 gs_effect_set_texture(srcp,src);
 gs_effect_set_texture(resultp,f->output);
 struct vec4 coords{};
 vec4_set(&coords,float(region.square_x)/w,float(region.square_y)/h,
          float(region.side)/w,float(region.side)/h);
 gs_effect_set_vec4(roi,&coords);
 gs_effect_set_float(blend,f->mix);
 while(gs_effect_loop(f->effect,"Draw"))
  gs_draw_sprite(src,0,w,h);
}
}
obs_source_info sight_migan_inpaint_filter_info={
 .id="lll.sight.migan_inpaint_filter",
 .type=OBS_SOURCE_TYPE_FILTER,
 .output_flags=OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW,
 .get_name=get_name,.create=create,.destroy=destroy,
 .get_defaults=defaults,.get_properties=properties,
 .update=update,.video_render=render
};
