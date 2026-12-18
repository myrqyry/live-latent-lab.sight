#include <string_view>
#include <callback/proc.h>
#include <obs.h>
#include "../src/migan/painted-mask.hpp"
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
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
#include <QApplication>
#include <QDialog>
#include <QDialogButtonBox>
#include <QMouseEvent>
#include <QPushButton>
#include <QSpinBox>
#include <QTimer>
#include <memory>
#endif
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
// The Vulkan worker's established convention is 255 = replace, 0 = keep.
// Compare every unselected byte, including alpha and holes inside the crop.
bool painted_frame(const Frame& input,const Frame& output,const sight::migan::PaintedMask& mask,bool inverse=false){
 if(input.size()!=size_t(W)*H*4||output.size()!=input.size())return false;
 unsigned selected_changes=0;
 for(uint32_t y=0;y<H;++y)for(uint32_t x=0;x<W;++x){
    auto off=(size_t(y)*W+x)*4;
    const bool selected=mask.at_uv((x+.5)/W,(y+.5)/H)!=inverse;
    const bool changed=!std::equal(input.begin()+off,input.begin()+off+4,output.begin()+off);
    if(input[off+3]!=output[off+3]||(changed&&!selected))return false;
    selected_changes+=selected&&changed;
 }
 return selected_changes>=20;
}
bool painted_vulkan_test(obs_source_t* source,obs_source_t* filter,const Frame& input){
 using sight::migan::PaintedMask;
 using sight::migan::save_mask;
 using sight::migan::load_mask;
 auto ring=[](int x) {
    PaintedMask mask;mask.source_width=W;mask.source_height=H;
    mask.dab(x,60,13,true);mask.dab(x,60,6,false);
    return mask;
 };
 const auto first=ring(70), second=ring(105);
 auto different=first;different.source_width=W*2;
 const auto packed=save_mask(first);
 if(load_mask(packed)!=std::optional{first}||load_mask(packed+"0")||load_mask("v1:x0:b")||
    !first.bounds()||first.at_uv(70.5/128,60.5/128)||different.matches(W,H)){std::cerr<<"MIGAN_PAINT codec failed\n";return false;}
 auto set=[&](const PaintedMask& mask){
    auto* patch=obs_data_create();
    obs_data_set_int(patch,"mask_mode",1);
    const auto value=save_mask(mask);obs_data_set_string(patch,"painted_mask",value.c_str());
    obs_source_update(filter,patch);obs_data_release(patch);
 };
 set(first);
 bool hole=false;
 for(int i=0;i<100&&!hole;++i){
    const auto frame=grab(source);
    if(painted_frame(input,frame,first)){
        hole=!painted_frame(input,frame,first,true);
        break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
 }
 if(!hole){std::cerr<<"MIGAN_PAINT exact hole / inverse failed\n";return false;}
 // Submit another frame to the prior mask, then replace it without waiting
 // for the Vulkan response. The old generation may not tint the new crop.
 grab(source);
 set(second);
 bool repaint=false;
 bool applied_frame=false;
 for(int i=0;i<100&&!repaint;++i){
    const auto frame=grab(source);
    if(painted_frame(input,frame,second)){repaint=true;break;}
    // libobs can defer obs_source_update until its own video tick. Once dry
    // output reports the update, any older worker result is a regression.
    if(frame==input)applied_frame=true;
    else if(applied_frame||i>=4||!painted_frame(input,frame,first)){
       std::cerr<<"MIGAN_PAINT stale or invalid repaint at "<<i<<"\n";return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
 }
 set(different);
 bool aspect=true,dry=false;
 for(int i=0;i<12;++i){
    const auto frame=grab(source);
    if(frame==input)dry=true;
    else if(dry||i>=4||!painted_frame(input,frame,second))aspect=false;
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
 }
 aspect=aspect&&dry;
 std::cout<<"MIGAN_PAINTED_VULKAN exact_hole_and_outside="<<hole
          <<" repaint_no_stale="<<repaint<<" geometry_dry="<<aspect<<"\n";
 return hole&&repaint&&aspect;
}
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
bool editor_test(obs_source_t* source){
 auto* opts=obs_data_create();
 obs_data_set_bool(opts,"effect_enabled",false);
 obs_data_set_string(opts,"model_path","");
 auto* filter=obs_source_create("lll.sight.migan_inpaint_filter","editor only",opts,nullptr);
 obs_data_release(opts);
 if(!filter)return false;
 obs_source_filter_add(source,filter);
 auto read=[&] {
    auto* settings=obs_source_get_settings(filter);
    std::array values{obs_data_get_int(settings,"region_x"),obs_data_get_int(settings,"region_y"),
        obs_data_get_int(settings,"region_width"),obs_data_get_int(settings,"region_height")};
    obs_data_release(settings);return values;
 };
 auto run=[&](bool apply) {
    auto* properties=obs_source_properties(filter);
    auto* editor=obs_properties_get(properties,"migan_visual_mask_editor");
    if(!editor){obs_properties_destroy(properties);return false;}
    int ticks=0;
    bool interaction=false;
    QTimer timer;timer.setInterval(35);
    QObject::connect(&timer,&QTimer::timeout,&timer,[&]{
        auto* dialog=qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if(!dialog||dialog->objectName()!="sightMiganMaskEditor")return;
        grab(source);
        auto* buttons=dialog->findChild<QDialogButtonBox*>();
        auto* canvas=dialog->findChild<QWidget*>("sightMiganMaskCanvas");
        if(++ticks>100){dialog->reject();return;}
        if(!canvas||!buttons||!buttons->button(QDialogButtonBox::Ok)->isEnabled())return;
        const double scale=std::min(double(canvas->width())/W,double(canvas->height())/H);
        const double left=(canvas->width()-W*scale)/2,top=(canvas->height()-H*scale)/2;
        auto point=[&](double x,double y){return QPointF(left+x*W*scale,top+y*H*scale);};
        auto drag=[&](QPointF from,QPointF to){
            auto send=[&](QEvent::Type type,QPointF p,Qt::MouseButton button,Qt::MouseButtons held){
                QMouseEvent event(type,p,canvas->mapToGlobal(p),button,held,Qt::NoModifier);
                QCoreApplication::sendEvent(canvas,&event);
            };
            send(QEvent::MouseButtonPress,from,Qt::LeftButton,Qt::LeftButton);
            send(QEvent::MouseMove,to,Qt::NoButton,Qt::LeftButton);
            send(QEvent::MouseButtonRelease,to,Qt::LeftButton,Qt::NoButton);
        };
        drag(point(.10,.15),point(.35,.40));
        drag(point(.20,.25),point(.30,.35));
        std::array<int,4> expect{20,25,25,25};
        const auto snapshot=canvas->grab().toImage();
        const auto light=point(.56,.10)*snapshot.devicePixelRatio();
        const auto dark=point(.90,.10)*snapshot.devicePixelRatio();
        interaction=!snapshot.isNull()&&snapshot.pixelColor(light.toPoint()).red()>
            snapshot.pixelColor(dark.toPoint()).red()+20;
        for(int i=0;i<4;++i){
            auto* spin=dialog->findChild<QSpinBox*>(QString("sightMiganCoord%1").arg(i));
            interaction=interaction&&spin&&spin->value()==expect[i];
        }
        auto* span=dialog->findChild<QSpinBox*>("sightMiganCoord2");
        auto* left_spin=dialog->findChild<QSpinBox*>("sightMiganCoord0");
        if(span&&left_spin){
            left_spin->setValue(0);span->setValue(80); // wider than source's shorter axis
            interaction=interaction&&!buttons->button(QDialogButtonBox::Ok)->isEnabled();
            span->setValue(25);left_spin->setValue(20);
        }else interaction=false;
        if(apply)buttons->button(QDialogButtonBox::Ok)->click();
        else buttons->button(QDialogButtonBox::Cancel)->click();
    });
    timer.start();
    const bool refresh=obs_property_button_clicked(editor,filter);
    timer.stop();obs_properties_destroy(properties);
    return interaction&&refresh==apply;
 };
 const auto initial=read();
 bool cancelled=run(false)&&read()==initial;
 const bool applied=run(true)&&read()==std::array<long long,4>{20,25,25,25};
 auto run_paint=[&](bool apply){
    auto* props=obs_source_properties(filter);
    auto* button=obs_properties_get(props,"migan_painted_mask_editor");
    if(!button){obs_properties_destroy(props);return false;}
    int ticks=0;bool interacted=false;
    QTimer timer;timer.setInterval(35);
    QObject::connect(&timer,&QTimer::timeout,&timer,[&]{
        auto* dialog=qobject_cast<QDialog*>(QApplication::activeModalWidget());
        if(!dialog||dialog->objectName()!="sightMiganPaintEditor")return;
        grab(source);
        auto* buttons=dialog->findChild<QDialogButtonBox*>();
        auto* canvas=dialog->findChild<QWidget*>("sightMiganPaintCanvas");
        if(++ticks>100){dialog->reject();return;}
        if(!canvas||!buttons||!buttons->button(QDialogButtonBox::Ok)->isEnabled())return;
        const double scale=std::min(double(canvas->width())/W,double(canvas->height())/H);
        const double left=(canvas->width()-W*scale)/2,top=(canvas->height()-H*scale)/2;
        auto point=[&](double x,double y){return QPointF(left+x*W*scale,top+y*H*scale);};
        auto drag=[&](QPointF from,QPointF to,Qt::MouseButton b){
            auto send=[&](QEvent::Type type,QPointF p,Qt::MouseButton button,Qt::MouseButtons held){
                QMouseEvent event(type,p,canvas->mapToGlobal(p),button,held,Qt::NoModifier);
                QCoreApplication::sendEvent(canvas,&event);
            };
            send(QEvent::MouseButtonPress,from,b,b);
            send(QEvent::MouseMove,to,Qt::NoButton,b);
            send(QEvent::MouseButtonRelease,to,b,Qt::NoButton);
        };
        drag(point(.32,.40),point(.56,.40),Qt::LeftButton);
        drag(point(.44,.40),point(.44,.40),Qt::RightButton);
        interacted=true;
        buttons->button(apply?QDialogButtonBox::Ok:QDialogButtonBox::Cancel)->click();
    });
    timer.start();const bool changed=obs_property_button_clicked(button,filter);timer.stop();
    obs_properties_destroy(props);
    return interacted&&changed==apply;
 };
 const bool paint_cancel=run_paint(false);
 auto* before=obs_source_get_settings(filter);
 const bool no_mutation=obs_data_get_int(before,"mask_mode")==0&&std::string_view(obs_data_get_string(before,"painted_mask")).empty();
 obs_data_release(before);
 const bool paint_apply=run_paint(true);
 auto* after=obs_source_get_settings(filter);
 const auto mask=sight::migan::load_mask(obs_data_get_string(after,"painted_mask"));
 const bool painted=obs_data_get_int(after,"mask_mode")==1&&mask&&mask->matches(W,H)&&
    mask->at_uv(.34,.40)&&!mask->at_uv(.44,.40)&&mask->at_uv(.54,.40);
 obs_data_release(after);
 std::cout<<"MIGAN_EDITOR_PAINT erase_hole="<<painted<<" cancel_unchanged="<<(paint_cancel&&no_mutation)
          <<" apply="<<paint_apply<<"\n";
 const auto delta=difference(picture(),grab(source));
 const bool dry=delta>=0&&delta<=.01;
 obs_source_filter_remove(source,filter);
 obs_source_release(filter);
 std::cout<<"MIGAN_EDITOR_DRAW_MOVE_CLAMP cancel="<<cancelled<<" apply="<<applied<<" dry="<<dry<<"\n";
 return cancelled&&applied&&dry&&paint_cancel&&no_mutation&&paint_apply&&painted;
}
#endif
}
int main(int argc,char**argv){
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
 const bool edit=argc==5&&std::string_view(argv[4])=="--editor";
 int qt_argc=1;char* qt_argv[]={argv[0],nullptr};
 std::unique_ptr<QApplication> app;
 if(edit)app=std::make_unique<QApplication>(qt_argc,qt_argv);
 if(argc!=4&&!edit)return 2;
#else
 if(argc!=4)return 2;
#endif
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
#ifdef SIGHT_HAVE_MIGAN_MASK_EDITOR
 if(edit){
    const bool pass=editor_test(source);
    obs_source_release(source);obs_shutdown();
    return pass?0:19;
 }
#endif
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
  if(!painted_vulkan_test(source,filter,input)){std::cerr<<"MIGAN_PAINTED_VULKAN_FAIL\n";return 27;}
 }
 obs_source_filter_remove(source,filter);
 obs_source_release(filter);obs_source_release(source);
 obs_shutdown();
 std::cout<<"REAL_MIGAN_OBS_FILTER "<<(changed?"PASS":"FAIL")<<std::endl;
 return changed?0:8;
}
