#include "core/sight_snapshot_v1.h"
#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <util/platform.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>

namespace {
using namespace std::chrono_literals;
constexpr unsigned edge=512;
void render(obs_source_t* source){
    obs_enter_graphics();
    auto* target=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(target&&gs_texrender_begin(target,edge,edge)){
        gs_matrix_identity();
        gs_ortho(0,edge,0,edge,-100,100);
        obs_source_video_render(source);
        gs_texrender_end(target);
    }
    if(target)gs_texrender_destroy(target);
    obs_leave_graphics();
}
bool read_hand(obs_source_t* source,obs_source_t* reader,const char* name,uint64_t after,sight_snapshot_v1& frame){
    const auto end=std::chrono::steady_clock::now()+8s;
    do{
        render(source);
        frame={};frame.abi_version=SIGHT_SNAPSHOT_ABI_V1;frame.struct_size=sizeof(frame);
        calldata_t call{};
        calldata_set_string(&call,"channel","hand-gate-qualification");
        calldata_set_int(&call,"max_age_ms",1000);
        calldata_set_ptr(&call,"snapshot",&frame);
        const bool ready=proc_handler_call(obs_source_get_proc_handler(reader),"sight_tracking_read_v1",&call)&&
            calldata_bool(&call,"available");
        calldata_free(&call);
        if(ready&&frame.kind==SIGHT_SNAPSHOT_HAND&&frame.hands_count>0&&
           frame.point_count==21&&frame.sequence>after&&std::strcmp(name,frame.gesture[0])==0)return true;
        std::this_thread::sleep_for(30ms);
    }while(std::chrono::steady_clock::now()<end);
    return false;
}
}
int main(int argc,char** argv){
    if(argc!=8||!obs_startup("en-US",argv[7],nullptr))return 2;
    obs_video_info vi{};vi.graphics_module="libobs-opengl";vi.fps_num=30;vi.fps_den=1;
    vi.base_width=vi.output_width=edge;vi.base_height=vi.output_height=edge;
    vi.output_format=VIDEO_FORMAT_RGBA;vi.scale_type=OBS_SCALE_DISABLE;
    if(obs_reset_video(&vi)!=OBS_VIDEO_SUCCESS)return 3;
    obs_module_t *sight=nullptr,*images=nullptr;
    if(obs_open_module(&sight,argv[1],argv[2])!=MODULE_SUCCESS||!obs_init_module(sight)||
       obs_open_module(&images,argv[3],nullptr)!=MODULE_SUCCESS||!obs_init_module(images))return 4;

    auto* cfg=obs_data_create();
    obs_data_set_string(cfg,"file",argv[4]);
    auto* source=obs_source_create("image_source","Gesture fixture",cfg,nullptr);
    obs_data_release(cfg);
    cfg=obs_data_create();
    obs_data_set_string(cfg,"tracking_mode","hand");
    obs_data_set_string(cfg,"hand_model_path",argv[5]);
    obs_data_set_string(cfg,"hand_mediapipe_runtime",argv[6]);
    obs_data_set_string(cfg,"hand_signal_channel","hand-gate-qualification");
    obs_data_set_bool(cfg,"hand_draw_overlay",false);
    obs_data_set_int(cfg,"hand_inference_cadence",1);
    obs_data_set_int(cfg,"hand_inference_edge",512);
    auto* tracker=obs_source_create("lll.sight.unified_tracking_filter","Gesture publisher",cfg,nullptr);
    obs_data_release(cfg);
    auto* reader=obs_source_create_private("lll.sight.tracking_receiver_filter","Read gesture",nullptr);
    if(!source||!tracker||!reader)return 5;
    obs_source_filter_add(source,tracker);obs_source_inc_showing(source);
    sight_snapshot_v1 initial{},suppressed{},restored{};
    const bool baseline=read_hand(source,reader,"Thumb_Up",0,initial);
    auto labels=[&](const char* value){
        auto* update=obs_data_create();obs_data_set_string(update,"hand_gesture_labels",value);
        obs_source_update(tracker,update);obs_data_release(update);
    };
    labels("Victory");
    const bool filtered=baseline&&read_hand(source,reader,"",initial.sequence,suppressed)&&
        suppressed.gesture_score[0]>.25f&&
        std::abs(suppressed.gesture_score[0]-initial.gesture_score[0])<.1f&&
        std::abs(suppressed.hands[0][0].x-initial.hands[0][0].x)<.05f&&
        std::abs(suppressed.pinch[0]-initial.pinch[0])<.1f;
    labels("Thumb_Up");
    const bool recovered=filtered&&read_hand(source,reader,"Thumb_Up",suppressed.sequence,restored);
    obs_source_dec_showing(source);obs_source_filter_remove(source,tracker);
    obs_source_release(tracker);obs_source_release(reader);obs_source_release(source);
    obs_wait_for_destroy_queue();obs_shutdown();
    std::cout<<"HAND_GESTURE_GATE_OBS baseline="<<baseline<<" suppressed="<<filtered<<" restored="<<recovered<<"\n";
    return !(baseline&&filtered&&recovered);
}
