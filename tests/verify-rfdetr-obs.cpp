#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <chrono>
#include <thread>
#include <iostream>
#include <string>
#include <cstdlib>
using namespace std::chrono_literals;
static void render(obs_source_t* s){
    obs_enter_graphics();
    auto* tr=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    if(gs_texrender_begin(tr,768,576)){
        gs_ortho(0,768,0,576,-100,100);
        obs_source_video_render(s);gs_texrender_end(tr);
    }
    gs_texrender_destroy(tr);obs_leave_graphics();
}
static bool snapshot(obs_source_t* f,bool expected){
    calldata_t d{};
    const bool ok=proc_handler_call(obs_source_get_proc_handler(f),"sight_object_read_v1",&d);
    const bool available=calldata_bool(&d,"available");
    const auto count=calldata_int(&d,"count");
    const char* raw=calldata_string(&d,"objects_json");
    const std::string json=raw?raw:"";
    calldata_free(&d);
    if(!expected)return ok&&!available&&count==0;
    if(ok&&available&&count==2&&json.find("dog")!=std::string::npos&&json.find("bicycle")!=std::string::npos){
        std::cout<<"RF-DETR OBS objects: "<<json<<"\n";return true;
    }
    return false;
}
static bool wait(obs_source_t* s,obs_source_t* f,bool expected){
    const auto end=std::chrono::steady_clock::now()+10s;
    do{render(s);if(snapshot(f,expected))return true;std::this_thread::sleep_for(33ms);}
    while(std::chrono::steady_clock::now()<end);
    return false;
}
int main(int argc,char** argv){
    if(argc!=6||!obs_startup("en-US",std::getenv("SIGHT_SMOKE_MODULE_CONFIG_ROOT"),nullptr))return 2;
    obs_video_info v{};v.graphics_module="libobs-opengl";v.fps_num=30;v.fps_den=1;
    v.base_width=v.output_width=768;v.base_height=v.output_height=576;
    v.output_format=VIDEO_FORMAT_RGBA;v.colorspace=VIDEO_CS_DEFAULT;v.range=VIDEO_RANGE_DEFAULT;v.scale_type=OBS_SCALE_DISABLE;
    if(obs_reset_video(&v)!=OBS_VIDEO_SUCCESS)return 3;
    obs_module_t* m=nullptr;
    if(obs_open_module(&m,argv[1],argv[2])!=MODULE_SUCCESS||!obs_init_module(m))return 4;
    obs_module_t* image=nullptr;
    if(obs_open_module(&image,argv[3],"/usr/local/share/obs/obs-plugins/image-source")!=MODULE_SUCCESS||!obs_init_module(image))return 5;
    auto* d=obs_data_create();obs_data_set_string(d,"file",argv[4]);
    auto* source=obs_source_create("image_source","RF-DETR fixture",d,nullptr);obs_data_release(d);
    d=obs_data_create();obs_data_set_string(d,"tracking_mode","object");
    obs_data_set_string(d,"object_model_path",argv[5]);
    obs_data_set_int(d,"object_max_objects",2);
    obs_data_set_int(d,"object_min_score",50);
    obs_data_set_int(d,"object_inference_cadence",1);
    obs_data_set_int(d,"object_inference_edge",640);
    obs_data_set_bool(d,"object_draw_overlay",true);
    auto* f=obs_source_create("lll.sight.unified_tracking_filter","RF-DETR tracking",d,nullptr);
    obs_data_release(d);
    if(!source||!f)return 6;
    obs_source_filter_add(source,f);obs_source_inc_showing(source);
    if(const char* device=std::getenv("SIGHT_ONNX_DEVICE");device&&std::string_view(device)=="cpu"){
        bool refused=false;
        for(int i=0;i<200&&!refused;++i){
            render(source);
            calldata_t status{};auto* h=obs_source_get_proc_handler(f);
            const bool ok=proc_handler_call(h,"sight_inference_status_v1",&status);
            const std::string phase=calldata_string(&status,"phase")?calldata_string(&status,"phase"):"";
            const std::string error=calldata_string(&status,"error")?calldata_string(&status,"error"):"";
            refused=ok&&phase=="failed"&&error.find("CUDA disabled")!=std::string::npos&&snapshot(f,false);
            calldata_free(&status);if(!refused)std::this_thread::sleep_for(33ms);
        }
        obs_source_dec_showing(source);obs_source_filter_remove(source,f);obs_source_release(f);obs_source_release(source);
        obs_wait_for_destroy_queue();obs_shutdown();
        std::cout<<"RFDETR_OBS_CPU_REFUSAL passed="<<refused<<"\n";return !refused;
    }
    const bool detected=wait(source,f,true);
    auto* props=obs_source_properties(f);
    auto* status=obs_properties_get(props,"sight_backend_status");
    const char* desc=status?obs_property_description(status):nullptr;
    const bool cuda=desc&&std::string(desc).find("ONNX Runtime CUDA")!=std::string::npos;
    obs_properties_destroy(props);
    bool category_ok=true;
    {
        d=obs_source_get_settings(f);
        obs_data_set_int(d,"object_max_objects",1);
        obs_data_set_int(d,"object_category_mode",1);
        obs_data_set_string(d,"object_category_labels","dog");
        obs_source_update(f,d);obs_data_release(d);
        category_ok=false;
        const auto deadline=std::chrono::steady_clock::now()+10s;
        do{
            render(source);
            calldata_t snapshot{};
            const bool ok=proc_handler_call(obs_source_get_proc_handler(f),"sight_object_read_v1",&snapshot);
            const char* json=calldata_string(&snapshot,"objects_json");
            category_ok=ok&&calldata_bool(&snapshot,"available")&&calldata_int(&snapshot,"count")==1&&
                json&&std::string(json).find("dog")!=std::string::npos&&
                std::string(json).find("bicycle")==std::string::npos;
            calldata_free(&snapshot);
            if(category_ok)break;
            std::this_thread::sleep_for(33ms);
        }while(std::chrono::steady_clock::now()<deadline);
        std::cout<<"SIGHT_OBS_CATEGORY_FILTER_BEFORE_CAP pass="<<category_ok<<"\n";
    }
    d=obs_data_create();obs_data_set_string(d,"object_model_path","/missing/model.onnx");
    obs_source_update(f,d);obs_data_release(d);
    const bool stale_cleared=wait(source,f,false);
    obs_source_dec_showing(source);obs_source_filter_remove(source,f);
    obs_source_release(f);obs_source_release(source);obs_shutdown();
    std::cout<<"detected="<<detected<<" cuda="<<cuda<<" stale_cleared="<<stale_cleared<<"\n";
    return category_ok&&detected&&cuda&&stale_cleared?0:1;
}
