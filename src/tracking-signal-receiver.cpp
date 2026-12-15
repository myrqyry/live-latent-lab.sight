#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <util/platform.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "core/tracking_signal_bus.hpp"
#include "core/analysis_capture.hpp"
#include "core/tracking_discovery.hpp"
#include "core/sight_snapshot_export.hpp"
#include "core/tracking_overlay.hpp"

namespace {
constexpr const char* Channel = "signal_channel";
constexpr const char* Timeout = "signal_max_age_ms";
constexpr const char* OverlayEdge = "overlay_resolution";

struct Receiver {
    obs_source_t* context = nullptr;
    std::mutex settings_mutex;
    std::string channel;
    unsigned max_age = 750;
    uint32_t edge = 512;

    bool auto_frame=false;
    std::atomic<sight::OutputAspect> output_aspect{sight::OutputAspect::Source};
    sight::AutoFrameConfig framing;
    sight::AutoFrame camera;
    std::chrono::steady_clock::time_point frame_time{};
    uint64_t camera_publisher=0;
    std::string camera_channel;
    uint32_t camera_w=0,camera_h=0;
    bool framing_announced=false;
    sight::SourceIdentity camera_source{};
    std::atomic<const char*> frame_status{"waiting"};
    std::atomic<int64_t> status_time{0};

    uint64_t last_sequence = 0;
    std::atomic<int64_t> snapshot_copies{0}, snapshot_reuses{0}, uploads{0};
    uint32_t overlay_width = 0, overlay_height = 0;
    gs_texrender_t* source_render = nullptr;
    gs_texture_t* overlay_texture = nullptr;
    gs_effect_t* shader = nullptr;
    bool announced_first = false;
};

int64_t status_now(){
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void set_status(Receiver* f,const char* status){
    f->frame_status.store(status);f->status_time.store(status_now());
}
const char* current_status(Receiver* f){
    if(!f)return "waiting";
    const auto time=f->status_time.load();
    return !time||status_now()-time>2000?"not_rendering":f->frame_status.load();
}
const char* status_label(const char* code){
    const std::string_view s(code);
    if(s=="tracking")return "Tracking subject";
    if(s=="holding")return "Subject lost — holding camera";
    if(s=="idle")return "No subject — returning to allowed area";
    if(s=="missing")return "No signal — check channel and producer";
    if(s=="expired")return "Signal expired — check tracking runtime";
    if(s=="busy")return "Signal busy — retrying";
    if(s=="wrong_source")return "Wrong camera — select a channel on this source";
    if(s=="unknown_source")return "Unverified camera — waiting for source identity";
    if(s=="unsupported")return "Hands cannot drive camera framing";
    if(s=="dimensions")return "Source dimensions differ — check filter alignment";
    if(s=="hdr")return "HDR input — framing bypassed";
    if(s=="render_error")return "Crop rendering unavailable — bypassed";
    if(s=="overlay")return "Overlay mode";
    if(s=="not_rendering")return "Not rendered recently — open an active source";
    return "Waiting for camera";
}
void read_frame_status(void* data,calldata_t* params){
    const auto* code=current_status(static_cast<Receiver*>(data));
    calldata_set_string(params,"status",code);
}
bool refresh_frame_status(obs_properties_t* p,obs_property_t*,void* data){
    if(auto* status=obs_properties_get(p,"frame_status"))
        obs_property_set_description(status,status_label(current_status(static_cast<Receiver*>(data))));
    return true;
}
const char* get_name(void*) { return "lll.sight Tracking Signal Receiver"; }
void get_defaults(obs_data_t* settings) {
    obs_data_set_default_string(settings, Channel, "face");
    obs_data_set_default_int(settings, Timeout, 750);
    obs_data_set_default_int(settings, OverlayEdge, 512);
    obs_data_set_default_bool(settings,"auto_frame",false);
    obs_data_set_default_int(settings,"frame_output_aspect",0);
    obs_data_set_default_double(settings,"frame_margin",.65);
    obs_data_set_default_double(settings,"frame_max_zoom",2.5);
    obs_data_set_default_double(settings,"frame_pan_seconds",.35);
    obs_data_set_default_double(settings,"frame_zoom_seconds",.55);
    obs_data_set_default_double(settings,"frame_dead_zone",.08);
    obs_data_set_default_double(settings,"frame_hold_seconds",.75);
    obs_data_set_default_double(settings,"frame_area_scale",1);
    for(const char* key:{"frame_area_x","frame_area_y","frame_subject_x","frame_subject_y"})
        obs_data_set_default_double(settings,key,0);
    obs_data_set_default_bool(settings,"frame_advanced",false);
    obs_data_set_default_int(settings,"frame_preset",0);
}
void update(void* data, obs_data_t* settings) {
    auto* f = static_cast<Receiver*>(data);
    const auto* channel = obs_data_get_string(settings, Channel);
    const auto max_age = static_cast<unsigned>(
        std::clamp<int64_t>(obs_data_get_int(settings, Timeout),100,5000));
    const auto edge = static_cast<uint32_t>(
        std::clamp<int64_t>(obs_data_get_int(settings,OverlayEdge),128,1024));
    std::lock_guard lock(f->settings_mutex);
    f->channel = channel ? channel : "";
    f->max_age = max_age;
    f->edge = edge;
    f->auto_frame=obs_data_get_bool(settings,"auto_frame");
    f->output_aspect.store(f->auto_frame?static_cast<sight::OutputAspect>(
        std::clamp<int64_t>(obs_data_get_int(settings,"frame_output_aspect"),0,3)):sight::OutputAspect::Source);
    f->status_time.store(0);
    f->framing={float(obs_data_get_double(settings,"frame_margin")),
        float(obs_data_get_double(settings,"frame_max_zoom")),
        float(obs_data_get_double(settings,"frame_pan_seconds")),
        float(obs_data_get_double(settings,"frame_zoom_seconds")),
        float(obs_data_get_double(settings,"frame_dead_zone")),
        float(obs_data_get_double(settings,"frame_hold_seconds")),
        float(obs_data_get_double(settings,"frame_area_scale")),
        float(obs_data_get_double(settings,"frame_area_x")),
        float(obs_data_get_double(settings,"frame_area_y")),
        float(obs_data_get_double(settings,"frame_subject_x")),
        float(obs_data_get_double(settings,"frame_subject_y"))};
    // The sequence/texture remain graphics-thread owned. Changing channels
    // forces a new sequence or transparent passthrough immediately.
}
// A per-source, read-only OBS procedure avoids C++ inter-plugin linkage and
// disappears when this private receiver source is released. The caller owns
// the full versioned output buffer; nothing is retained across the call.
void read_tracking_snapshot_v1(void*, calldata_t* params)
{
    void* buffer = nullptr;
    const char* channel = nullptr;
    long long max_age = 0;
    const bool inputs_ok =
        calldata_get_ptr(params, "snapshot", &buffer) &&
        calldata_get_string(params, "channel", &channel) &&
        calldata_get_int(params, "max_age_ms", &max_age);
    const bool available = inputs_ok && max_age >= 1 && max_age <= 5000 &&
        sight::export_tracking_snapshot(channel, static_cast<unsigned>(max_age),
                                        static_cast<sight_snapshot_v1*>(buffer));
    calldata_set_bool(params, "available", available);
}
void list_tracking_v1(void* ptr,calldata_t* params){
    void* inventory=nullptr;
    if(!calldata_get_ptr(params,"inventory",&inventory)||!inventory)return;
    auto* f=static_cast<Receiver*>(ptr);
    sight::discovery::export_inventory(f->context,static_cast<obs_data_t*>(inventory));
    blog(LOG_DEBUG,"[Sight/Signals] SIGHT_INVENTORY_V1_20261118_C621");
}
void receiver_stats(void* data,calldata_t* params) {
    auto* f=static_cast<Receiver*>(data);
    calldata_set_int(params,"copies",f->snapshot_copies.load());
    calldata_set_int(params,"reuses",f->snapshot_reuses.load());
    calldata_set_int(params,"uploads",f->uploads.load());
}
void* create(obs_data_t* settings, obs_source_t* context) {
    auto* f = new Receiver;
    f->context = context;
    update(f,settings);
    auto* procedures = obs_source_get_proc_handler(context);
    if (procedures)
        proc_handler_add(procedures,
            "void sight_tracking_read_v1(in string channel, in int max_age_ms, in ptr snapshot, out bool available)",
            read_tracking_snapshot_v1, nullptr);
    if(procedures)proc_handler_add(procedures,
        "void sight_tracking_list_v1(in ptr inventory)",list_tracking_v1,f);
    if(procedures)proc_handler_add(procedures,
        "void sight_tracking_receiver_stats_v1(out int copies, out int reuses, out int uploads)",
        receiver_stats,f);
    if(procedures)proc_handler_add(procedures,
        "void sight_autoframe_status_v1(out string status)",read_frame_status,f);
    return f;
}
void destroy(void* data) {
    auto* f = static_cast<Receiver*>(data);
    obs_enter_graphics();
    if(f->source_render) gs_texrender_destroy(f->source_render);
    if(f->overlay_texture) gs_texture_destroy(f->overlay_texture);
    if(f->shader) gs_effect_destroy(f->shader);
    obs_leave_graphics();
    delete f;
}
bool frame_visibility(obs_properties_t* props,obs_property_t*,obs_data_t* d) {
    const bool advanced=obs_data_get_bool(d,"frame_advanced");
    const bool framing=obs_data_get_bool(d,"auto_frame");
    const double area=obs_data_get_double(d,"frame_area_scale");
    for(const char* key:{"frame_dead_zone","frame_hold_seconds","frame_area_scale","frame_area_x","frame_area_y"})
        if(auto* p=obs_properties_get(props,key))obs_property_set_visible(p,advanced);
    for(const char* key:{"frame_area_x","frame_area_y"})
        if(auto* p=obs_properties_get(props,key))obs_property_set_enabled(p,std::isfinite(area)&&area<1.);
    if(auto* p=obs_properties_get(props,OverlayEdge))obs_property_set_visible(p,!framing);
    return true;
}
bool frame_apply_preset(obs_properties_t*,obs_property_t*,obs_data_t* d){
    const auto preset=sight::framing_preset(int(obs_data_get_int(d,"frame_preset")));
    if(!preset)return false;
    obs_data_set_double(d,"frame_margin",preset->margin);
    obs_data_set_double(d,"frame_max_zoom",preset->max_zoom);
    obs_data_set_double(d,"frame_pan_seconds",preset->pan_seconds);
    obs_data_set_double(d,"frame_zoom_seconds",preset->zoom_seconds);
    obs_data_set_double(d,"frame_dead_zone",preset->dead_zone);
    obs_data_set_double(d,"frame_hold_seconds",preset->hold_seconds);
    // Momentary action, not a persistent preset claim after manual edits.
    obs_data_set_int(d,"frame_preset",0);
    return true;
}
obs_properties_t* properties(void* data) {
    auto* p=obs_properties_create();
    auto* f=static_cast<Receiver*>(data);
    auto* channel=sight::discovery::add_picker(p,f?f->context:nullptr,
        Channel,"Receive tracking channel","face",{},true);
    obs_property_set_long_description(channel,
        "Read the named Face/Body/Hand Motion or framing matte publisher in this OBS process. "
        "No additional MediaPipe inference. Coordinates are normalized to "
        "the publisher's video; align sources for accurate overlay.");
    obs_properties_add_int_slider(p,Timeout,"Signal expiry (ms)",100,5000,50);
    auto* size=obs_properties_add_list(p,OverlayEdge,"Overlay texture resolution",
                                       OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(size,"256 px",256);
    obs_property_list_add_int(size,"512 px",512);
    obs_property_list_add_int(size,"1024 px",1024);
    auto* framing=obs_properties_create();
    obs_properties_add_text(framing,"frame_help",
        "Uses the selected Face, Body, WholeBody or Matte channel. Place after its tracking filter on the same camera, turn off the producer overlay, and keep matching coordinates. No additional model. Choose source aspect or a cropped output format; SDR tracking only.",OBS_TEXT_INFO);
    obs_properties_add_text(framing,"frame_status",status_label(current_status(f)),OBS_TEXT_INFO);
    obs_properties_add_button2(framing,"frame_status_refresh","Refresh camera status",refresh_frame_status,f);
    auto* aspect=obs_properties_add_list(framing,"frame_output_aspect","Output aspect",OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(aspect,"Source (unchanged)",0);
    obs_property_list_add_int(aspect,"Portrait (9:16)",1);
    obs_property_list_add_int(aspect,"Square (1:1)",2);
    obs_property_list_add_int(aspect,"Landscape (16:9)",3);
    obs_property_set_long_description(aspect,"Changes output dimensions to the largest matching rectangle within the source. Bypassed tracking fits the source without stretching.");
    auto* preset=obs_properties_add_list(framing,"frame_preset","Apply framing preset",
        OBS_COMBO_TYPE_LIST,OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(preset,"Choose a preset…",0);
    obs_property_list_add_int(preset,"Tight portrait",1);
    obs_property_list_add_int(preset,"Wide presenter",2);
    obs_property_list_add_int(preset,"Balanced / reset framing and motion",3);
    obs_property_list_add_int(preset,"Fast response",4);
    obs_property_list_add_int(preset,"Cinematic smooth",5);
    obs_property_set_long_description(preset,"Applies margin, zoom limit and motion only. Preserves the channel, area and subject position.");
    obs_property_set_modified_callback(preset,frame_apply_preset);
    obs_properties_add_float_slider(framing,"frame_margin","Margin per side (subject fraction)",0,2,.05);
    auto* zoom=obs_properties_add_float_slider(framing,"frame_max_zoom","Maximum zoom (x)",1,8,.1);
    obs_property_set_long_description(zoom,"Relative to the allowed camera area. 1x shows the whole area.");
    obs_properties_add_float_slider(framing,"frame_subject_x","Subject position left / right",-.5,.5,.025);
    obs_properties_add_float_slider(framing,"frame_subject_y","Subject position up / down",-.5,.5,.025);
    obs_properties_add_float_slider(framing,"frame_pan_seconds","Movement smoothing (s)",0,2,.05);
    obs_properties_add_float_slider(framing,"frame_zoom_seconds","Zoom smoothing (s)",0,2,.05);
    auto* advanced=obs_properties_add_bool(framing,"frame_advanced","Show advanced settings");
    obs_property_set_modified_callback(advanced,frame_visibility);
    obs_properties_add_float_slider(framing,"frame_dead_zone","Dead zone (view fraction)",0,.5,.01);
    obs_properties_add_float_slider(framing,"frame_hold_seconds","Hold after subject loss (s)",0,5,.1);
    auto* area=obs_properties_add_float_slider(framing,"frame_area_scale","Allowed area (source fraction)",.25,1,.01);
    obs_property_set_long_description(area,"When tracking is lost, returns to the selected output aspect within this area.");
    obs_property_set_modified_callback(area,frame_visibility);
    obs_properties_add_float_slider(framing,"frame_area_x","Area position left / right",-1,1,.025);
    obs_properties_add_float_slider(framing,"frame_area_y","Area position up / down",-1,1,.025);
    auto* group=obs_properties_add_group(p,"auto_frame","Auto-frame instead of overlay",OBS_GROUP_CHECKABLE,framing);
    obs_property_set_modified_callback(group,frame_visibility);
    auto* current=f?obs_source_get_settings(f->context):obs_data_create();
    if(!f)get_defaults(current);
    frame_visibility(p,nullptr,current);
    obs_data_release(current);
    return p;
}

void reset_camera(Receiver* f) {
    f->camera.reset();f->frame_time={};f->camera_publisher=0;
    f->camera_w=f->camera_h=0;f->camera_channel.clear();f->camera_source={};
}
bool ensure_shader(Receiver* f) {
    if(!f->shader){
        auto* path=obs_module_file("sight-tracking-overlay.effect");
        if(path){
            char* errors=nullptr;f->shader=gs_effect_create_from_file(path,&errors);
            if(errors){blog(LOG_ERROR,"[Sight/Signals] Shader: %s",errors);bfree(errors);}
            bfree(path);
        }
    }
    return f->shader!=nullptr;
}
gs_texture_t* capture(Receiver* f,obs_source_t* target,uint32_t w,uint32_t h) {
    if(!f->source_render)f->source_render=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->source_render)return nullptr;
    gs_texrender_reset(f->source_render);
    if(!gs_texrender_begin(f->source_render,w,h))return nullptr;
    gs_projection_push();gs_matrix_push();gs_matrix_identity();
    gs_ortho(0,float(w),0,float(h),-100,100);
    sight_draw_analysis_source(target);
    gs_matrix_pop();gs_projection_pop();gs_texrender_end(f->source_render);
    return gs_texrender_get_texture(f->source_render);
}
sight::FrameSize output_size(Receiver* f,uint32_t w,uint32_t h){
    return sight::frame_output_size(w,h,f->output_aspect.load());
}
sight::FrameSize output_size(Receiver* f){
    auto* target=obs_filter_get_target(f->context);
    return target?output_size(f,obs_source_get_base_width(target),obs_source_get_base_height(target)):sight::FrameSize{0,0};
}
uint32_t get_width(void* data){return output_size(static_cast<Receiver*>(data)).w;}
uint32_t get_height(void* data){return output_size(static_cast<Receiver*>(data)).h;}
// Preserve all upstream pixels on a tracking/render failure. A non-native
// output fits the original inside the selected dimensions, without stretching.
void bypass_frame(Receiver* f,uint32_t w,uint32_t h,sight::FrameSize out){
    if(w==out.w&&h==out.h){obs_source_skip_video_filter(f->context);return;}
    const float scale=std::min(float(out.w)/w,float(out.h)/h);
    gs_matrix_push();
    gs_matrix_translate3f((out.w-w*scale)/2,(out.h-h*scale)/2,0);
    gs_matrix_scale3f(scale,scale,1);
    obs_source_skip_video_filter(f->context);
    gs_matrix_pop();
}
void render_framing(Receiver* f,obs_source_t* target,uint32_t w,uint32_t h,
                    const std::string& channel,unsigned max_age,sight::AutoFrameConfig config, sight::SourceIdentity source_id,sight::FrameSize out) {
    config.crop_x=float(out.w)/w;config.crop_y=float(out.h)/h;
    const gs_color_space preferred=GS_CS_SRGB;
    if(gs_get_color_space()!=GS_CS_SRGB||obs_source_get_color_space(target,1,&preferred)!=GS_CS_SRGB){
        reset_camera(f);set_status(f,"hdr");bypass_frame(f,w,h,out);return;
    }
    if(f->camera_w!=w||f->camera_h!=h||f->camera_channel!=channel||f->camera_source!=source_id){
        reset_camera(f);f->camera_w=w;f->camera_h=h;f->camera_channel=channel;f->camera_source=source_id;
    }
    sight::FramingSignal signal;
    const auto status=sight::TrackingSignalBus::try_read_framing(channel,std::chrono::milliseconds(max_age),signal,source_id);
    if(status==sight::FramingRead::WrongSource||status==sight::FramingRead::UnknownSource||
       status==sight::FramingRead::Unsupported){
        reset_camera(f);
        set_status(f,status==sight::FramingRead::WrongSource?"wrong_source":
            status==sight::FramingRead::UnknownSource?"unknown_source":"unsupported");
        bypass_frame(f,w,h,out);return;
    }
    if(status==sight::FramingRead::Ready){
        if(signal.width!=w||signal.height!=h){
            reset_camera(f);set_status(f,"dimensions");bypass_frame(f,w,h,out);return;
        }
        if(f->camera_publisher&&f->camera_publisher!=signal.publisher)f->camera.reset();
        f->camera_publisher=signal.publisher;
    }
    const auto now=std::chrono::steady_clock::now();
    const auto dt=f->frame_time.time_since_epoch().count()?std::chrono::duration<float>(now-f->frame_time).count():0.f;
    f->frame_time=now;
    const auto crop=f->camera.step(signal.subject,dt,config);
    set_status(f,f->camera.tracking()?"tracking":f->camera.holding()?"holding":
        status==sight::FramingRead::Missing?"missing":status==sight::FramingRead::Expired?"expired":
        status==sight::FramingRead::Busy?"busy":"idle");
    if(crop.w>=.99999f&&crop.h>=.99999f&&out.w==w&&out.h==h){obs_source_skip_video_filter(f->context);return;}
    if(!ensure_shader(f)){set_status(f,"render_error");bypass_frame(f,w,h,out);return;}
    auto* technique=gs_effect_get_technique(f->shader,"AutoFrame");
    auto* frame=gs_effect_get_param_by_name(f->shader,"original_frame");
    auto* param=gs_effect_get_param_by_name(f->shader,"camera_crop");
    if(!technique||!frame||!param){set_status(f,"render_error");bypass_frame(f,w,h,out);return;}
    auto* texture=capture(f,target,w,h);
    if(!texture){set_status(f,"render_error");bypass_frame(f,w,h,out);return;}
    vec4 rect;vec4_set(&rect,crop.x,crop.y,crop.w,crop.h);
    gs_effect_set_texture(frame,texture);gs_effect_set_vec4(param,&rect);
    while(gs_effect_loop(f->shader,"AutoFrame"))gs_draw_sprite(texture,0,out.w,out.h);
    if(!f->framing_announced){
        blog(LOG_INFO,"[Sight/Signals] SIGHT_AUTO_FRAME_20261206 crop=%.4f,%.4f,%.4f",crop.x,crop.y,crop.w);
        f->framing_announced=true;
    }
}

void render(void* data, gs_effect_t*) {
    auto* f=static_cast<Receiver*>(data);
    auto* target=obs_filter_get_target(f->context);
    auto* parent=obs_filter_get_parent(f->context);
    if(!target || !parent) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    const uint32_t w=obs_source_get_base_width(target);
    const uint32_t h=obs_source_get_base_height(target);
    if(!w||!h) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    std::string channel;
    unsigned max_age=0;
    uint32_t edge=0;
    bool framing=false;
    sight::FrameSize out{w,h};
    sight::AutoFrameConfig config;
    {
        std::unique_lock lock(f->settings_mutex,std::try_to_lock);
        if(!lock){bypass_frame(f,w,h,output_size(f,w,h));return;}
        channel=f->channel;
        max_age=f->max_age;
        edge=f->edge;
        framing=f->auto_frame;config=f->framing;out=output_size(f,w,h);
    }

    if(framing){
        const char* uuid=obs_source_get_uuid(parent);
        render_framing(f,target,w,h,channel,max_age,config,sight::source_identity(uuid?uuid:""),out);return;
    }
    set_status(f,"overlay");
    if(f->frame_time.time_since_epoch().count())reset_camera(f);

    const uint32_t longest=std::max(w,h);
    const uint32_t ow=std::max(1u,uint32_t(uint64_t(w)*edge/longest));
    const uint32_t oh=std::max(1u,uint32_t(uint64_t(h)*edge/longest));
    const uint64_t known=f->overlay_texture && ow==f->overlay_width &&
        oh==f->overlay_height ? f->last_sequence : 0;
    sight::TrackingSignal signal;
    const auto read=sight::TrackingSignalBus::read_if_changed(
        channel,std::chrono::milliseconds(max_age),known,signal);
    if(read==sight::TrackingRead::Unavailable) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    if(read==sight::TrackingRead::Unchanged)++f->snapshot_reuses;
    if(read==sight::TrackingRead::Changed) {
        ++f->snapshot_copies;
        if(signal.data.landmarks.empty()) {
            f->last_sequence=0;
            obs_source_skip_video_filter(f->context);
            return;
        }
        // Do not certify a sequence until its pixels have transferred.
        f->last_sequence=0;
        auto overlay=sight::draw_tracking_overlay(
            ow,oh,signal.kind,signal.data);
        if(overlay.empty()) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        if(!f->overlay_texture || ow!=f->overlay_width || oh!=f->overlay_height) {
            if(f->overlay_texture) gs_texture_destroy(f->overlay_texture);
            f->overlay_texture=gs_texture_create(ow,oh,GS_RGBA,1,nullptr,GS_DYNAMIC);
            f->overlay_width=ow;
            f->overlay_height=oh;
        }
        if(!f->overlay_texture) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        uint8_t* mapped=nullptr;
        uint32_t pitch=0;
        if(!gs_texture_map(f->overlay_texture,&mapped,&pitch)) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        const bool ok=mapped && pitch>=ow*4;
        if(ok)for(uint32_t y=0;y<oh;++y)
            std::memcpy(mapped+size_t(y)*pitch,overlay.data()+size_t(y)*ow*4,ow*4);
        gs_texture_unmap(f->overlay_texture);
        if(!ok) {
            obs_source_skip_video_filter(f->context);
            return;
        }
        ++f->uploads;
        f->last_sequence=signal.sequence;
        if(!f->announced_first) {
            blog(LOG_INFO,"[Sight/Signals] First shared tracking signal '%s': %zu landmarks",
                 channel.c_str(),signal.data.landmarks.size());
            f->announced_first=true;
        }
    }
    if(!f->shader) {
        auto* path=obs_module_file("sight-tracking-overlay.effect");
        if(path) {
            char* errors=nullptr;
            f->shader=gs_effect_create_from_file(path,&errors);
            if(errors) {
                blog(LOG_ERROR,"[Sight/Signals] Shader: %s",errors);
                bfree(errors);
            }
            bfree(path);
        }
    }
    if(!f->shader) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    if(!f->source_render)
        f->source_render=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(!f->source_render) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    gs_texrender_reset(f->source_render);
    if(!gs_texrender_begin(f->source_render,w,h)) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    gs_projection_push();
    gs_matrix_push();
    gs_matrix_identity();
    gs_ortho(0,float(w),0,float(h),-100,100);
    sight_draw_analysis_source(target);
    gs_matrix_pop();
    gs_projection_pop();
    gs_texrender_end(f->source_render);
    auto* tex=gs_texrender_get_texture(f->source_render);
    auto* color_param=gs_effect_get_param_by_name(f->shader,"original_frame");
    auto* mask_param=gs_effect_get_param_by_name(f->shader,"tracking_overlay");
    if(!tex||!color_param||!mask_param) {
        obs_source_skip_video_filter(f->context);
        return;
    }
    gs_effect_set_texture(color_param,tex);
    gs_effect_set_texture(mask_param,f->overlay_texture);
    while(gs_effect_loop(f->shader,"Draw"))
        gs_draw_sprite(tex,0,w,h);
}
}
struct obs_source_info sight_tracking_receiver_filter_info = {
    .id="lll.sight.tracking_receiver_filter",
    .type=OBS_SOURCE_TYPE_FILTER,
    .output_flags=OBS_SOURCE_VIDEO|OBS_SOURCE_CUSTOM_DRAW,
    .get_name=get_name,
    .create=create,
    .destroy=destroy,
    .get_width=get_width,
    .get_height=get_height,
    .get_defaults=get_defaults,
    .get_properties=properties,
    .update=update,
    .video_render=render,
};
