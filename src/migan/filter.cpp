#include "common/worker-model-health.hpp"
#include <obs-module.h>
#include <graphics/graphics.h>
#include "ipc.hpp"
#include "migan/painted-mask.hpp"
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
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
#include "migan/mask-editor.hpp"
#include <QApplication>
#include <QMessageBox>
#include <QThread>
#endif

namespace {
constexpr const char* TITLE="lll.sight Object Removal (MI-GAN)";
constexpr const char* MODEL="model_path";
constexpr const char* ENABLED="effect_enabled";
constexpr const char* MIX="blend_strength";
constexpr const char* RX="region_x";
constexpr const char* RY="region_y";
constexpr const char* RW="region_width";
constexpr const char* RH="region_height";
constexpr const char* MASK_MODE="mask_mode";
constexpr const char* PAINT="painted_mask";
using sight::migan::PaintedMask;
using sight::migan::mask_side;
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
 std::shared_ptr<const PaintedMask> painted;
 bool operator==(const Region&) const = default;
 bool valid() const {return side>0&&object.w>0&&object.h>0;}
};
Region finish_region(Region r){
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
 return finish_region(std::move(r));
}
Region make_region(uint32_t w,uint32_t h,const sight::migan::MaskBounds& bounds){
 if(!w||!h||w>8192||h>8192)return {};
 Region r;
 r.source_w=int(w);r.source_h=int(h);
 const int x=bounds.left*r.source_w/mask_side,y=bounds.top*r.source_h/mask_side;
 const int right=(bounds.right*r.source_w+mask_side-1)/mask_side;
 const int bottom=(bounds.bottom*r.source_h+mask_side-1)/mask_side;
 r.object={x,y,right-x,bottom-y};
 return finish_region(std::move(r));
}
std::vector<uint8_t> make_mask(const Region& r) {
 std::vector<uint8_t> mask(RES*RES,0);
 if(!r.valid())return mask;
 for(int y=0;y<RES;y++){
  const double srcy=r.square_y+(y+0.5)*r.side/RES;
  for(int x=0;x<RES;x++){
   const double srcx=r.square_x+(x+0.5)*r.side/RES;
   mask[size_t(y)*RES+x] =
    r.painted?(r.painted->at_uv(srcx/r.source_w,srcy/r.source_h)?255:0):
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
 std::string stored_paint;
 std::shared_ptr<const PaintedMask> painted;
 std::optional<sight::migan::MaskBounds> painted_bounds;
 bool paint_mode=false;
 sight_worker_health::Issue issue=sight_worker_health::Issue::None;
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
 gs_texture_t* mask_texture=nullptr;
 std::shared_ptr<const PaintedMask> texture_mask;
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
 std::mutex preview_mutex;
 std::atomic<uint64_t> preview_request{0};
 uint64_t preview_ticket=0; // UI thread only
 sight::migan::MaskPreview preview;
 bool editor_open=false; // UI thread only
#endif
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
   auto issue=path.empty()?sight_worker_health::Issue::None:sight_worker_health::before_start(worker,path);
   const bool loaded=!path.empty()&&issue==sight_worker_health::Issue::None&&process.start(worker,path);
   if(!path.empty()&&!loaded&&issue==sight_worker_health::Issue::None)
    issue=sight_worker_health::Issue::StartFailed;
   {
    std::lock_guard lk(f->control_mutex);
    if(f->wanted_path!=path||f->load_required)continue;
    f->issue=issue;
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
   {std::lock_guard lock(f->control_mutex);
    if(!f->load_required)f->issue=sight_worker_health::Issue::FrameFailed;
    f->ready=false;f->wants_frame=false;
   }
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
sight_worker_health::Snapshot read_health(Filter*f){
 std::lock_guard lock(f->control_mutex);
 std::lock_guard result(f->result_mutex);
 const auto issue=f->effect?f->issue:sight_worker_health::Issue::MissingShader;
 return {f->wanted_path,"Local Vulkan inpainting worker",issue,f->enabled,f->ready,now_ms(),f->output_stamp,MAX_AGE_MS};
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
 f->paint_mode=obs_data_get_int(d,MASK_MODE)==1;
 f->stored_paint=obs_data_get_string(d,PAINT);
 if(auto mask=sight::migan::load_mask(f->stored_paint)){
    f->painted_bounds=mask->bounds();f->painted=std::make_shared<PaintedMask>(std::move(*mask));
 }

 f->rx=int(obs_data_get_int(d,RX));f->ry=int(obs_data_get_int(d,RY));
 f->rw=int(obs_data_get_int(d,RW));f->rh=int(obs_data_get_int(d,RH));
 f->enabled=obs_data_get_bool(d,ENABLED);
 f->mix=float(std::clamp(obs_data_get_double(d,MIX),0.,1.));
 f->load_required=!f->wanted_path.empty();
 auto*proc=obs_source_get_proc_handler(source);
 proc_handler_add(proc,sight_worker_health::signature,[](void*d,calldata_t*out){
  sight_worker_health::write(read_health(static_cast<Filter*>(d)),out);
 },f);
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
 if(f->mask_texture)gs_texture_destroy(f->mask_texture);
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
  if(path!=f->wanted_path){f->wanted_path=path;load=true;f->issue=sight_worker_health::Issue::None;}
  const bool paint_mode=obs_data_get_int(d,MASK_MODE)==1;
  const std::string paint=obs_data_get_string(d,PAINT);
  const bool paint_changed=f->paint_mode!=paint_mode||f->stored_paint!=paint;
  f->paint_mode=paint_mode;
  if(f->stored_paint!=paint){
      f->stored_paint=paint;f->painted.reset();f->painted_bounds.reset();
      if(auto mask=sight::migan::load_mask(paint)){
         f->painted_bounds=mask->bounds();f->painted=std::make_shared<PaintedMask>(std::move(*mask));
      }
  }
  if(load||changed||paint_changed||enabled!=oldenabled){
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
 obs_data_set_default_int(d,MASK_MODE,0);
 obs_data_set_default_string(d,PAINT,"");
 obs_data_set_default_int(d,RX,40);obs_data_set_default_int(d,RY,20);
 obs_data_set_default_int(d,RW,20);obs_data_set_default_int(d,RH,50);
}
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
sight::OcrEditorRect read_mask(obs_data_t* settings){
 return {int(obs_data_get_int(settings,RX)),int(obs_data_get_int(settings,RY)),
         int(obs_data_get_int(settings,RW)),int(obs_data_get_int(settings,RH))};
}
bool open_mask_editor(obs_properties_t*,obs_property_t*,void* data){
 auto* f=static_cast<Filter*>(data);
 auto* app=qobject_cast<QApplication*>(QCoreApplication::instance());
 if(!f||!app||app->thread()!=QThread::currentThread()||f->editor_open)return false;
 const std::unique_ptr<obs_source_t,decltype(&obs_source_release)> source(obs_source_get_ref(f->source),obs_source_release);
 if(!source)return false;
 auto* target=obs_filter_get_target(source.get());
 const std::unique_ptr<obs_source_t,decltype(&obs_source_release)> retained_target(
    target?obs_source_get_ref(target):nullptr,obs_source_release);
 if(!retained_target)return false;
 const auto w=obs_source_get_base_width(target),h=obs_source_get_base_height(target);
 if(!w||!h)return false;
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> current(obs_source_get_settings(source.get()),obs_data_release);
 if(!current)return false;
 const auto initial=read_mask(current.get());
 const auto initial_mode=obs_data_get_int(current.get(),MASK_MODE);
 f->editor_open=true;
 blog(LOG_INFO,"[Sight/MI-GAN] SIGHT_MIGAN_MASK_EDITOR_20261218 opened");
 auto result=sight::migan::edit_mask(initial,w,h,
  [f] {
   std::lock_guard lock(f->preview_mutex);
   f->preview={};f->preview_request=++f->preview_ticket;
  },[f]()->std::optional<sight::migan::MaskPreview> {
   std::unique_lock lock(f->preview_mutex,std::try_to_lock);
   if(!lock||f->preview.image.isNull())return {};
   auto snapshot=std::move(f->preview);f->preview={};return snapshot;
  },[w,h](sight::OcrEditorRect rect)->std::optional<QRect>{
   const auto crop=make_region(w,h,rect.x,rect.y,rect.w,rect.h);
   if(!crop.valid())return {};
   return QRect(crop.square_x,crop.square_y,crop.side,crop.side);
  });
 {
  std::lock_guard lock(f->preview_mutex);f->preview_request=0;f->preview={};
 }
 f->editor_open=false;
 if(!result||(*result==sight::ocr_editor_clamp(initial)&&initial_mode==0))return false;
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> live(obs_source_get_settings(source.get()),obs_data_release);
 if(!live||read_mask(live.get())!=initial||obs_data_get_int(live.get(),MASK_MODE)!=initial_mode||
    obs_filter_get_target(source.get())!=target||
    !obs_filter_get_parent(source.get())||obs_source_get_base_width(target)!=w||obs_source_get_base_height(target)!=h){
    QMessageBox::warning(QApplication::activeWindow(),QObject::tr("lll.sight · MI-GAN mask"),
        QObject::tr("The source or mask changed while editing. Reopen the editor to try again."));
    return false;
 }
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> patch(obs_data_create(),obs_data_release);
 if(!patch)return false;
 obs_data_set_int(patch.get(),MASK_MODE,0);
 obs_data_set_int(patch.get(),RX,result->x);obs_data_set_int(patch.get(),RY,result->y);
 obs_data_set_int(patch.get(),RW,result->w);obs_data_set_int(patch.get(),RH,result->h);
 obs_source_update(source.get(),patch.get());
 // Returning true asks OBS to refresh only after the property callback unwinds.
 return true;
}
bool open_paint_editor(obs_properties_t*,obs_property_t*,void* data){
 auto* f=static_cast<Filter*>(data);
 auto* app=qobject_cast<QApplication*>(QCoreApplication::instance());
 if(!f||!app||app->thread()!=QThread::currentThread()||f->editor_open)return false;
 const std::unique_ptr<obs_source_t,decltype(&obs_source_release)> source(obs_source_get_ref(f->source),obs_source_release);
 if(!source)return false;
 auto* target=obs_filter_get_target(source.get());
 const std::unique_ptr<obs_source_t,decltype(&obs_source_release)> retained_target(
    target?obs_source_get_ref(target):nullptr,obs_source_release);
 if(!retained_target)return false;
 const auto w=obs_source_get_base_width(target),h=obs_source_get_base_height(target);
 if(!w||!h)return false;
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> current(obs_source_get_settings(source.get()),obs_data_release);
 if(!current)return false;
 const auto initial_mode=obs_data_get_int(current.get(),MASK_MODE);
 const std::string initial_paint=obs_data_get_string(current.get(),PAINT);
 auto initial=sight::migan::load_mask(initial_paint).value_or(PaintedMask{});
 f->editor_open=true;
 blog(LOG_INFO,"[Sight/MI-GAN] SIGHT_MIGAN_PAINT_EDITOR_20261218 opened");
 auto result=sight::migan::paint_mask(std::move(initial),w,h,
  [f] {
   std::lock_guard lock(f->preview_mutex);
   f->preview={};f->preview_request=++f->preview_ticket;
  },[f]()->std::optional<sight::migan::MaskPreview> {
   std::unique_lock lock(f->preview_mutex,std::try_to_lock);
   if(!lock||f->preview.image.isNull())return {};
   auto snapshot=std::move(f->preview);f->preview={};return snapshot;
  },[w,h](sight::migan::MaskBounds bounds)->std::optional<QRect>{
   const auto crop=make_region(w,h,bounds);
   if(!crop.valid())return {};
   return QRect(crop.square_x,crop.square_y,crop.side,crop.side);
  });
 {
  std::lock_guard lock(f->preview_mutex);f->preview_request=0;f->preview={};
 }
 f->editor_open=false;
 if(!result)return false;
 const auto encoded=sight::migan::save_mask(*result);
 if(initial_mode==1&&encoded==initial_paint)return false;
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> live(obs_source_get_settings(source.get()),obs_data_release);
 if(!live||obs_data_get_int(live.get(),MASK_MODE)!=initial_mode||
    initial_paint!=obs_data_get_string(live.get(),PAINT)||obs_filter_get_target(source.get())!=target||
    !obs_filter_get_parent(source.get())||obs_source_get_base_width(target)!=w||obs_source_get_base_height(target)!=h){
    QMessageBox::warning(QApplication::activeWindow(),QObject::tr("lll.sight · MI-GAN mask"),
        QObject::tr("The source or mask changed while editing. Reopen the editor to try again."));
    return false;
 }
 const std::unique_ptr<obs_data_t,decltype(&obs_data_release)> patch(obs_data_create(),obs_data_release);
 if(!patch)return false;
 obs_data_set_int(patch.get(),MASK_MODE,1);obs_data_set_string(patch.get(),PAINT,encoded.c_str());
 obs_source_update(source.get(),patch.get());
 // Returning true asks OBS to refresh only after the property callback unwinds.
 return true;
}
#endif
obs_properties_t* properties(void* data){
 auto* p=obs_properties_create();
 sight_worker_health::add<Filter,read_health>(p,static_cast<Filter*>(data));
 obs_properties_add_bool(p,ENABLED,"Enable object removal");
 obs_properties_add_path(p,MODEL,"MI-GAN GGUF model",OBS_PATH_FILE,
                         "GGUF Model (*.gguf)",nullptr);
 auto* mode=obs_properties_add_list(p,MASK_MODE,"Mask shape",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
 obs_property_list_add_int(mode,"Rectangle",0);
 obs_property_list_add_int(mode,"Painted (static)",1);
 obs_property_set_long_description(mode,"Painted masks are fixed to source coordinates. Open Paint mask visually to draw one.");
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
 if(data){
    obs_properties_add_button2(p,"migan_visual_mask_editor","Edit rectangle visually…",open_mask_editor,data);
    obs_properties_add_button2(p,"migan_painted_mask_editor","Paint mask visually…",open_paint_editor,data);
 }
#endif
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
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
void maybe_capture_mask_preview(Filter* f,obs_source_t* target,unsigned sw,unsigned sh){
 const auto request=f->preview_request.load();
 if(!request||!sw||!sh)return;
 constexpr unsigned limit=640;
 const double scale=std::min(1.,double(limit)/std::max(sw,sh));
 const unsigned w=std::max(1u,unsigned(std::lround(sw*scale)));
 const unsigned h=std::max(1u,unsigned(std::lround(sh*scale)));
 const std::unique_ptr<gs_texrender_t,decltype(&gs_texrender_destroy)> output(gs_texrender_create(GS_RGBA,GS_ZS_NONE),gs_texrender_destroy);
 const std::unique_ptr<gs_stagesurf_t,decltype(&gs_stagesurface_destroy)> stage(gs_stagesurface_create(w,h,GS_RGBA),gs_stagesurface_destroy);
 if(!output||!stage||!gs_texrender_begin(output.get(),w,h))return;
 gs_projection_push();gs_matrix_push();gs_matrix_identity();
 gs_ortho(0,float(sw),0,float(sh),-100,100);
 vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
 auto* effect=obs_get_base_effect(OBS_EFFECT_DEFAULT);
 if(effect)while(gs_effect_loop(effect,"Draw"))obs_source_video_render(target);
 gs_matrix_pop();gs_projection_pop();gs_texrender_end(output.get());
 auto* texture=gs_texrender_get_texture(output.get());
 if(!texture)return;
 gs_stage_texture(stage.get(),texture);
 uint8_t* pixels=nullptr;uint32_t stride=0;
 if(!gs_stagesurface_map(stage.get(),&pixels,&stride))return;
 QImage copy;
 if(stride>=w*4)copy=QImage(pixels,int(w),int(h),int(stride),QImage::Format_RGBA8888).copy();
 gs_stagesurface_unmap(stage.get());
 if(copy.isNull())return;
 std::unique_lock lock(f->preview_mutex,std::try_to_lock);
 if(lock&&f->preview_request==request){
    f->preview={std::move(copy),sw,sh};f->preview_request=0;
 }
}
#endif
void render(void* data,gs_effect_t*){
 auto* f=static_cast<Filter*>(data);
 auto* target=obs_filter_get_target(f->source);
 if(!target||!obs_filter_get_parent(f->source)){
  obs_source_skip_video_filter(f->source);return;
 }
 const uint32_t w=obs_source_get_base_width(target);
 const uint32_t h=obs_source_get_base_height(target);
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
 maybe_capture_mask_preview(f,target,w,h);
#endif
 Region region;
 uint64_t revision=0;
 {
  std::unique_lock lock(f->control_mutex,std::try_to_lock);
  if(!lock){obs_source_skip_video_filter(f->source);return;}
  revision=f->generation;
  if(f->paint_mode){
   if(f->painted&&f->painted_bounds&&f->painted->matches(w,h)){
    region=make_region(w,h,*f->painted_bounds);region.painted=f->painted;
   }
  }else region=make_region(w,h,f->rx,f->ry,f->rw,f->rh);
 }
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
   if(f->generation!=revision){lk.unlock();obs_source_skip_video_filter(f->source);return;}
   std::unique_lock outlk(f->result_mutex,std::try_to_lock);
   if(!outlk){lk.unlock();obs_source_skip_video_filter(f->source);return;}
   f->region=region;
   revision=++f->generation;f->frame_ready=false;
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
      if(lk&&f->ready&&!f->load_required&&f->generation==revision){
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
 auto* mask=gs_effect_get_param_by_name(f->effect,"painted_mask");
 auto* masked=gs_effect_get_param_by_name(f->effect,"use_painted");
 if(!src||!srcp||!resultp||!roi||!blend||!mask||!masked){
  obs_source_skip_video_filter(f->source);return;
 }
 if(f->texture_mask!=region.painted){
  if(f->mask_texture)gs_texture_destroy(f->mask_texture);
  f->mask_texture=nullptr;f->texture_mask.reset();
  if(region.painted){
   const uint8_t* bitmap=region.painted->pixels.data();
   f->mask_texture=gs_texture_create(mask_side,mask_side,GS_R8,1,&bitmap,0);
   if(f->mask_texture)f->texture_mask=region.painted;
  }
 }
 if(region.painted&&!f->mask_texture){obs_source_skip_video_filter(f->source);return;}
 gs_effect_set_bool(masked,bool(region.painted));
 gs_effect_set_texture(mask,f->mask_texture?f->mask_texture:src);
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
