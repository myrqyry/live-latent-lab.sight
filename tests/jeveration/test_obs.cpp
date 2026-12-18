// Isolated actual module/source acceptance. No user scene or plugin writes.
#include <obs.h>
#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/vec4.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cstdlib>
#include <cmath>
#include "core/sight_still_map_v1.h"

namespace {
using namespace std::chrono_literals;
std::mutex ui_mutex;
std::vector<std::pair<obs_task_t,void*>> tasks;
void queue_ui(obs_task_t task,void* param,bool wait){
    if(wait){task(param);return;}
    std::lock_guard lock(ui_mutex);tasks.emplace_back(task,param);
}
void drain_ui(){
    std::vector<std::pair<obs_task_t,void*>> pending;
    {std::lock_guard lock(ui_mutex);pending.swap(tasks);}
    for(auto& t:pending)t.first(t.second);
}
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
using Properties=std::unique_ptr<obs_properties_t,decltype(&obs_properties_destroy)>;
std::string status(obs_source_t* s){
    Properties p(obs_source_properties(s),obs_properties_destroy);
    require(bool(p),"source properties unavailable");
    auto* v=obs_properties_get(p.get(),"status");require(v,"status missing");
    return obs_property_description(v);
}
void click(obs_source_t* s,const char* button){
    Properties p(obs_source_properties(s),obs_properties_destroy);
    require(bool(p),"source properties unavailable");
    auto* v=obs_properties_get(p.get(),button);require(v,"button missing");
    require(obs_property_button_clicked(v,s),"button did not refresh");
}
void await_status(obs_source_t* s,const std::string& expected){
    auto deadline=std::chrono::steady_clock::now()+90s;
    std::string last;
    while(std::chrono::steady_clock::now()<deadline){
        drain_ui();last=status(s);
        if(last.find(expected)!=std::string::npos)return;
        if(last.find("Generation failed")!=std::string::npos)throw std::runtime_error(last);
        std::this_thread::sleep_for(20ms);
    }
    throw std::runtime_error("Expected "+expected+", got "+last);
}
std::vector<uint8_t> draw(obs_source_t* source){
    std::vector<uint8_t> result;
    obs_enter_graphics();
    auto* tex=gs_texrender_create(GS_RGBA,GS_ZS_NONE);
    auto* stage=gs_stagesurface_create(512,512,GS_RGBA);
    if(tex&&stage&&gs_texrender_begin(tex,512,512)){
        vec4 clear;vec4_zero(&clear);gs_clear(GS_CLEAR_COLOR,&clear,0,0);
        gs_projection_push();gs_matrix_push();gs_matrix_identity();
        gs_ortho(0,512,0,512,-100,100);
        obs_source_video_render(source);
        gs_matrix_pop();gs_projection_pop();gs_texrender_end(tex);
        gs_stage_texture(stage,gs_texrender_get_texture(tex));
        uint8_t* data=nullptr;uint32_t pitch=0;
        if(gs_stagesurface_map(stage,&data,&pitch)){
            if(pitch>=512*4){
                result.resize(512*512*4);
                for(size_t y=0;y<512;y++)std::memcpy(result.data()+y*512*4,data+y*pitch,512*4);
            }
            gs_stagesurface_unmap(stage);
        }
    }
    if(stage)gs_stagesurface_destroy(stage);
    if(tex)gs_texrender_destroy(tex);
    obs_leave_graphics();
    return result;
}
bool exact(const std::vector<uint8_t>& rgba,const std::vector<uint8_t>& rgb){
    if(rgba.size()!=512*512*4)return false;
    for(size_t i=0;i<512*512;i++){
        if(rgba[i*4+3]!=255||rgba[i*4]!=rgb[i*3]||rgba[i*4+1]!=rgb[i*3+1]||rgba[i*4+2]!=rgb[i*3+2])return false;
    }
    return true;
}
bool read_map(obs_source_t* source,sight_still_map_view_v1& v){
    calldata_t args;calldata_init(&args);calldata_set_ptr(&args,"view",&v);
    bool available=false;bool ok=proc_handler_call(obs_source_get_proc_handler(source),SIGHT_STILL_MAP_PROC_V1,&args)&&calldata_get_bool(&args,"available",&available);
    calldata_free(&args);return ok&&available;
}
struct GraphicsScope{GraphicsScope(){obs_enter_graphics();}~GraphicsScope(){obs_leave_graphics();}};
uint64_t await_map(obs_source_t* source,uint32_t task,uint64_t prior=0){
    const auto deadline=std::chrono::steady_clock::now()+5s;
    while(std::chrono::steady_clock::now()<deadline){
        {GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
         if(read_map(source,v)&&v.task==task&&v.sequence!=prior){require(v.width==384&&v.height==288&&v.photo&&v.map,"map geometry");return v.sequence;}}
        std::this_thread::sleep_for(20ms);
    }
    throw std::runtime_error("Still map not published");
}
void verify_map(obs_source_t* source,uint32_t task,uint64_t sequence,const std::vector<float>& ref){
    GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
    require(read_map(source,v)&&v.task==task&&v.sequence==sequence,"wrong map publication");
    auto* tex=static_cast<gs_texture_t*>(v.map);
    const auto format=task==3?GS_RGBA32F:GS_R32F;
    require(gs_texture_get_color_format(tex)==format,"map is not float texture");
    auto* stage=gs_stagesurface_create(v.width,v.height,format);
    require(stage,"float map stage create failed");
    gs_stage_texture(stage,tex);
    uint8_t* bytes=nullptr;uint32_t pitch=0;
    bool mapped=gs_stagesurface_map(stage,&bytes,&pitch);
    bool good=mapped&&pitch>=v.width*(task==3?16:4);
    float delta=0;
    if(good)for(size_t y=0;y<v.height;y++)for(size_t x=0;x<v.width;x++){
        const auto* f=reinterpret_cast<const float*>(bytes+y*pitch)+x*(task==3?4:1);
        const auto i=y*v.width+x;
        for(int c=0;c<(task==3?3:1);c++)delta=std::max(delta,std::abs(f[c]-ref[i*(task==3?3:1)+c]));
        if(task==3&&f[3]!=1.f)good=false;
    }
    if(mapped)gs_stagesurface_unmap(stage);
    gs_stagesurface_destroy(stage);
    require(good&&delta<=(task==1?0.f:0.000003f),"float texture differs from numerical reference");
    std::cout<<"JEV_STILL_FLOAT_MAP task="<<task<<" max_delta="<<delta<<std::endl;
    sight_still_map_view_v1 wrong{99,sizeof(wrong)};
    require(!read_map(source,wrong),"unsupported ABI accepted");
}
void verify_setup_check(){
    namespace fs=std::filesystem;
    struct Asset { const char* path; uint64_t bytes; const char* digest; bool git_blob; };
    constexpr Asset base_assets[]{
#include "engines/jeveration_assets.inc"
    };
    const auto root=fs::path(std::getenv("SIGHT_SMOKE_MODULE_CONFIG_ROOT"))/
        ("jeveration-setup-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {
        fs::path path;
        ~Cleanup(){std::error_code ec;fs::remove_all(path,ec);}
    } cleanup{root};
    auto data=std::unique_ptr<obs_data_t,decltype(&obs_data_release)>(obs_data_create(),obs_data_release);
    auto* d=data.get();
    const auto source=std::unique_ptr<obs_source_t,decltype(&obs_source_release)>(
        obs_source_create_private("lll.sight.jeveration","Jeveration setup fixture",d),obs_source_release);
    require(bool(source),"setup source unavailable");
    auto check=[&]{
        Properties p(obs_source_properties(source.get()),obs_properties_destroy);
        auto* b=obs_properties_get(p.get(),"check_setup");
        auto* label=obs_properties_get(p.get(),"setup_status");
        require(b&&label,"setup readout missing");
        require(obs_property_button_clicked(b,source.get()),"setup callback refused");
        return std::string(obs_property_description(label));
    };
    auto apply=[&]{
        obs_source_update(source.get(),d);
        std::this_thread::sleep_for(90ms);drain_ui();
    };
    require(check().find("Choose the base model folder")!=std::string::npos,"missing path not explained");
    for(const auto& asset:base_assets){
        const auto path=root/asset.path;
        fs::create_directories(path.parent_path());
        std::ofstream(path).close();
        fs::resize_file(path,asset.bytes);
    }
    obs_data_set_string(d,"model_directory",root.c_str());apply();
    require(check().find("digests")!=std::string::npos,"matching file sizes must not claim full validation");
    fs::resize_file(root/"tokenizer/qwen/tokenizer.json",1);
    require(check().find("tokenizer/qwen/tokenizer.json")!=std::string::npos,"wrong tokenizer size not reported");
    for(const auto& asset:base_assets)if(std::string_view(asset.path)=="tokenizer/qwen/tokenizer.json")
        fs::resize_file(root/asset.path,asset.bytes);
    obs_data_set_string(d,"mode","hed");obs_data_set_bool(d,"complete_bundle",true);
    const auto image=root/"fixture.jpg";std::ofstream(image).put('x');
    obs_data_set_string(d,"source_image",image.c_str());apply();
    require(check().find("conditional backbone")!=std::string::npos,"conditional download gap not reported");
    obs_data_set_string(d,"mode","analyze_normal");apply();
    require(check().find("dense backbone")!=std::string::npos,"analysis download gap not reported");
    Properties p(obs_source_properties(source.get()),obs_properties_destroy);
    auto* mode=obs_properties_get(p.get(),"mode");
    require(obs_property_modified(mode,d),"mode callback refused");
    require(std::string(obs_property_description(obs_properties_get(p.get(),"setup_status"))).find("not yet checked")!=std::string::npos,
        "changing mode left previous preflight visible");
    require(status(source.get()).find("Ready")!=std::string::npos,"preflight unexpectedly started the generation worker");
    std::cout<<"JEV_SETUP_CHECK_PASS=1"<<std::endl;
}
void verify_presets(){
    auto props=[](const char* id){return Properties(obs_get_source_properties(id),obs_properties_destroy);};
    auto tip=[](obs_properties_t* p,const char* key){
        auto* v=obs_properties_get(p,key);require(v,"missing property");
        auto* text=obs_property_long_description(v);require(text&&*text,"missing tooltip");
    };
    auto apply=[](obs_properties_t* p,obs_data_t* d,const char* key,const char* id){
        auto* v=obs_properties_get(p,key);require(v,"preset property missing");
        obs_data_set_string(d,key,id);require(obs_property_modified(v,d),"preset callback refused");
        require(std::string(obs_data_get_string(d,key)).empty(),"preset is not momentary");
    };
    auto data=std::unique_ptr<obs_data_t,decltype(&obs_data_release)>(obs_data_create(),obs_data_release);
    auto* d=data.get();
    auto p=props("lll.sight.jeveration");require(bool(p),"Jeveration properties");
    obs_data_set_string(d,"mode","text");obs_data_set_string(d,"seed","7");obs_data_set_string(d,"model_directory","/chosen");
    obs_data_set_string(d,"source_image","/photo.png");
    for(auto* k:{"mode","complete_bundle","model_directory","source_image","prompt","seed","generate","cancel","export_map","prompt_preset"})tip(p.get(),k);
    auto* mode=obs_properties_get(p.get(),"mode");
    obs_property_modified(mode,d);
    require(obs_property_list_item_count(obs_properties_get(p.get(),"prompt_preset"))>=7,"text presets missing");
    apply(p.get(),d,"prompt_preset","cabin");
    require(std::string(obs_data_get_string(d,"prompt"))=="a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration","cabin prompt mismatch");
    require(std::string(obs_data_get_string(d,"seed"))=="7"&&std::string(obs_data_get_string(d,"model_directory"))=="/chosen"&&std::string(obs_data_get_string(d,"source_image"))=="/photo.png","prompt preset changed unrelated settings");
    obs_data_set_string(d,"mode","style");obs_property_modified(mode,d);
    apply(p.get(),d,"prompt_preset","anime");
    require(std::string(obs_data_get_string(d,"prompt"))=="Convert this image into a clean modern anime illustration, keep the same composition.","anime prompt mismatch");
    obs_data_set_string(d,"mode","analyze_seg");obs_property_modified(mode,d);
    require(!obs_property_visible(obs_properties_get(p.get(),"prompt_preset")),"analysis prompt presets visible");
#ifdef SIGHT_TEST_LIVE_SD_PRESETS
    p=props("lll.sight.native_sd_live_filter");require(bool(p),"live diffusion properties");
    for(auto* k:{"performance_preset","enabled","model_path","taesd_path","backend","prompt","negative_prompt","long_edge","steps","denoise","seed","vram_limit_mb"})tip(p.get(),k);
    obs_data_set_string(d,"backend","CUDA0");obs_data_set_string(d,"taesd_path","/chosen-tae");
    obs_data_set_string(d,"prompt","keep my prompt");obs_data_set_string(d,"model_path","/chosen-model");
    apply(p.get(),d,"performance_preset","compact");
    require(obs_data_get_int(d,"vram_limit_mb")==3072&&obs_data_get_int(d,"long_edge")==256,"compact profile mismatch");
    require(std::string(obs_data_get_string(d,"prompt"))=="keep my prompt"&&std::string(obs_data_get_string(d,"model_path"))=="/chosen-model","live preset changed content/model");
    obs_data_set_string(d,"backend","cpu");apply(p.get(),d,"performance_preset","compact");
    require(obs_data_get_int(d,"vram_limit_mb")==0,"CPU preset set GPU budget");
    apply(p.get(),d,"look_preset","ink");
    require(std::string(obs_data_get_string(d,"prompt")).find("ink")!=std::string::npos&&std::string(obs_data_get_string(d,"model_path"))=="/chosen-model","look preset altered model");
    std::cout<<"SIGHT_LIVE_SD_PRESETS_OK=1"<<std::endl;
#endif
    p=props("lll.sight.jeveration_map_filter");require(bool(p),"map properties");
    for(auto* k:{"effect_preset","class_id","density","strength","angle"})tip(p.get(),k);
    obs_data_set_int(d,"class_id",11);apply(p.get(),d,"effect_preset","mist");
    require(obs_data_get_int(d,"density")==12&&obs_data_get_int(d,"class_id")==11,"fog preset changed class");
#ifdef SIGHT_TEST_GENERATOR_PRESETS
    p=props("lll.sight.generator");require(bool(p),"generator properties");
    for(auto* k:{"motion_preset","prompt","width","height","steps","cfg_scale","seed"})tip(p.get(),k);
    obs_data_set_int(d,"frame_limit",120);obs_data_set_bool(d,"endless_mode",false);obs_data_set_string(d,"prompt","preserve");
    apply(p.get(),d,"motion_preset","orbit");
    require(obs_data_get_double(d,"rotation_deg")==.5&&obs_data_get_int(d,"frame_limit")==120&&!obs_data_get_bool(d,"endless_mode")&&std::string(obs_data_get_string(d,"prompt"))=="preserve","motion preset changed unrelated settings");
    apply(p.get(),d,"look_preset","pixel");
    require(std::string(obs_data_get_string(d,"prompt")).find("pixel art")!=std::string::npos&&obs_data_get_int(d,"frame_limit")==120,"generator look preset changed run limit");
    std::cout<<"SIGHT_GENERATOR_PRESETS_OK=1"<<std::endl;
#endif
    std::cout<<"SIGHT_GENERATIVE_PRESETS_OK=1"<<std::endl;
}
void change(obs_source_t* s,const char* key,const char* value){
    auto* settings=obs_source_get_settings(s);obs_data_set_string(settings,key,value);obs_source_update(s,settings);obs_data_release(settings);
    // Let the libobs video thread deliver the deferred source update.
    std::this_thread::sleep_for(100ms);drain_ui();
}
}
int main(int argc,char** argv){
    const char* config=std::getenv("SIGHT_SMOKE_MODULE_CONFIG_ROOT");
    if((argc==4&&std::string(argv[3])!="--properties")||(argc!=4&&argc!=5&&argc!=6&&argc!=8&&argc!=9&&argc!=10)||!config||!*config||!obs_startup("en-US",config,nullptr))return 2;
    obs_set_ui_task_handler(queue_ui);
    obs_source_t* source=nullptr;
    int rc=1;
    try{
        obs_video_info v{};v.graphics_module="libobs-opengl";v.fps_num=30;v.fps_den=1;
        v.base_width=v.output_width=v.base_height=v.output_height=512;
        v.output_format=VIDEO_FORMAT_RGBA;v.scale_type=OBS_SCALE_DISABLE;
        require(obs_reset_video(&v)==OBS_VIDEO_SUCCESS,"graphics initialization failed");
        obs_module_t* module=nullptr;
        require(obs_open_module(&module,argv[1],argv[2])==MODULE_SUCCESS&&obs_init_module(module),"module load failed");
        verify_presets();
        if(argc==4)verify_setup_check();
        if(argc==4){obs_shutdown();return 0;}
        auto* settings=obs_data_create();
        const bool bundled=std::getenv("JEVERATION_COMPLETE_BUNDLE")!=nullptr;
        obs_data_set_bool(settings,"complete_bundle",bundled);
        obs_data_set_string(settings,"model_directory",argv[3]);
        obs_data_set_string(settings,"prompt","a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration");
        obs_data_set_string(settings,"seed","42");
        source=obs_source_create_private("lll.sight.jeveration","Jeveration acceptance",settings);
        obs_data_release(settings);
        require(source&&obs_source_get_width(source)==512&&obs_source_get_height(source)==512,"source registration/dimensions");
        require(status(source).find("Ready")!=std::string::npos,"unexpected auto generation");
        std::ifstream f(argv[4],std::ios::binary);std::vector<uint8_t> ref(512*512*3);
        require(bool(f.read(reinterpret_cast<char*>(ref.data()),ref.size())),"reference missing");
        click(source,"generate");await_status(source,"Image ready");
        auto rgba=draw(source);
        require(exact(rgba,ref),"actual OBS rendered pixels differ from reference");
        std::cout<<"JEV_OBS_REFERENCE_EXACT=1"<<std::endl;
        change(source,"seed","7");click(source,"generate");await_status(source,"Generating:");
        click(source,"cancel");await_status(source,"Cancelled");
        require(draw(source)==rgba,"cancelled job replaced last image");
        std::cout<<"JEV_OBS_CANCEL_RETAINED=1"<<std::endl;
        change(source,"model_directory","/nonexistent-jeveration");click(source,"generate");
        await_status(source,"Generation failed");
        require(draw(source)==rgba,"failed job replaced last image");
        std::cout<<"JEV_OBS_ERROR_RETAINED=1"<<std::endl;
        change(source,"model_directory",argv[3]);change(source,"seed","42");
        click(source,"generate");await_status(source,"Image ready");
        require(exact(draw(source),ref),"recovered image mismatch");
        std::cout<<"JEV_OBS_RECOVERY_EXACT=1"<<std::endl;
        if(argc>=8){
            if(!bundled)change(source,"conditional_directory",argv[5]);change(source,"source_image",argv[6]);
            change(source,"mode","style");
            {Properties p(obs_source_properties(source),obs_properties_destroy);
             auto* d=obs_source_get_settings(source);obs_data_set_string(d,"prompt_preset","anime");
             require(obs_property_modified(obs_properties_get(p.get(),"prompt_preset"),d),"style preset did not apply");
             obs_source_update(source,d);obs_data_release(d);
             std::this_thread::sleep_for(100ms);drain_ui();}
            std::ifstream f2(argv[7],std::ios::binary);std::vector<uint8_t> edit_ref(512*512*3);
            require(bool(f2.read(reinterpret_cast<char*>(edit_ref.data()),edit_ref.size())),"edit reference missing");
            click(source,"generate");await_status(source,"Image ready");
            auto edited=draw(source);require(exact(edited,edit_ref),"style transfer render mismatch");
            std::cout<<"JEV_OBS_STYLE_EXACT=1"<<std::endl;
            change(source,"seed","7");click(source,"generate");await_status(source,"Generating:");
            click(source,"cancel");await_status(source,"Cancelled");require(draw(source)==edited,"edit cancellation replaced image");
            std::cout<<"JEV_OBS_STYLE_CANCEL_RETAINED=1"<<std::endl;
            change(source,"source_image","/nonexistent-image.png");click(source,"generate");await_status(source,"Generation failed");
            require(draw(source)==edited,"invalid source replaced image");
            std::cout<<"JEV_OBS_STYLE_ERROR_RETAINED=1"<<std::endl;
            change(source,"source_image",argv[6]);change(source,"seed","42");click(source,"generate");await_status(source,"Image ready");
            require(exact(draw(source),edit_ref),"style recovery mismatch");
            std::cout<<"JEV_OBS_STYLE_RECOVERY_EXACT=1"<<std::endl;
        }
        if(argc>=9){
            std::filesystem::path fixtures=argv[8];
            {Properties p(obs_source_properties(source),obs_properties_destroy);
             require(obs_property_list_item_count(obs_properties_get(p.get(),"mode"))==8,"generation mode list mismatch");}
            struct Case{const char* name;const char* caption;};
            for(auto item:{Case{"hed","A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon."},Case{"depth","A stack of pancakes with blueberries and syrup on a plate."},Case{"colorize",""}}){
                change(source,"mode",item.name);
                change(source,"prompt",item.caption);
                change(source,"source_image",(fixtures/(std::string(item.name)+".png")).c_str());
                {Properties p(obs_source_properties(source),obs_properties_destroy);
                 require(obs_property_visible(obs_properties_get(p.get(),"source_image")),"source image hidden");
                 require(obs_property_visible(obs_properties_get(p.get(),"prompt"))==(std::string(item.name)!="colorize"),"wrong prompt visibility");}
                std::ifstream f3(fixtures/(std::string(item.name)+"-output.rgb"),std::ios::binary);
                std::vector<uint8_t> expected(512*512*3);
                require(bool(f3.read(reinterpret_cast<char*>(expected.data()),expected.size()))&&f3.peek()==-1,"task reference missing");
                click(source,"generate");await_status(source,"Image ready");
                require(exact(draw(source),expected),"task rendered image differs");
                std::cout<<"JEV_OBS_TASK_EXACT="<<item.name<<std::endl;
            }
        }
        if(argc==6||argc==10){
            obs_source_inc_showing(source);
            uint64_t previous_sequence=0;
            std::filesystem::path fixtures=argv[argc-1];
            if(!bundled)change(source,"dense_directory",(fixtures/"dense-analysis-v1").c_str());
            change(source,"source_image",(fixtures/"room_1.png").c_str());
            change(source,"seed","not used");
            change(source,"prompt","");
            struct Case{const char* mode;const char* name;};
            {
                sight_still_map_view_v1 absent{SIGHT_STILL_MAP_ABI_V1,sizeof(absent)};
                GraphicsScope g;require(!read_map(source,absent),"generation exposed a still map");
            }
            for(auto item:{Case{"analyze_seg","seg"},Case{"analyze_depth","depth"},Case{"analyze_normal","normal"}}){
                change(source,"mode",item.mode);
                {Properties p(obs_source_properties(source),obs_properties_destroy);
                 require(obs_property_list_item_count(obs_properties_get(p.get(),"mode"))==8,"dense modes missing");
                 require(obs_property_visible(obs_properties_get(p.get(),"dense_directory"))==!bundled,"wrong dense folder visibility");
                 require(!obs_property_visible(obs_properties_get(p.get(),"conditional_directory")),"edit folder visible");
                 require(!obs_property_visible(obs_properties_get(p.get(),"prompt"))&&!obs_property_visible(obs_properties_get(p.get(),"seed")),"dense prompt or seed visible");}
                std::ifstream f4(fixtures/(std::string(item.name)+"-preview.rgb"),std::ios::binary);
                std::vector<uint8_t> expected(512*512*3);
                require(bool(f4.read(reinterpret_cast<char*>(expected.data()),expected.size()))&&f4.peek()==-1,"dense display reference missing");
                click(source,"generate");await_status(source,"Analysis ready");
                auto rendered=draw(source);require(rendered.size()==512*512*4,"dense render missing");
                int delta=0;
                for(size_t i=0;i<512*512;i++){
                    require(rendered[4*i+3]==255,"dense alpha");
                    for(int c=0;c<3;c++)delta=std::max(delta,std::abs(int(rendered[4*i+c])-int(expected[3*i+c])));
                }
                require(delta<=(std::string(item.name)=="seg"?0:1),"dense preview differs");
                std::cout<<"JEV_OBS_DENSE="<<item.name<<" max_delta="<<delta<<std::endl;
                const uint32_t task=std::string(item.name)=="seg"?1:std::string(item.name)=="depth"?2:3;
                auto sequence=await_map(source,task,previous_sequence);previous_sequence=sequence;
                std::ifstream fm(fixtures/(std::string(item.name)+"-reference.f32"),std::ios::binary);
                std::vector<float> numerical(384*288*(task==3?3:1));
                require(bool(fm.read(reinterpret_cast<char*>(numerical.data()),numerical.size()*4)),"numeric fixture missing");
                verify_map(source,task,sequence,numerical);
                auto export_file=std::filesystem::path(config)/(std::string(item.name)+".npy");
                require(!std::filesystem::exists(export_file),"export fixture exists");
                change(source,"export_path",export_file.c_str());
                click(source,"export_map");await_status(source,"Map saved");
                require(std::filesystem::is_regular_file(export_file),"saved map missing");
                require(draw(source)==rendered,"save changed preview");
                {GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
                 require(read_map(source,v)&&v.sequence==sequence,"save changed publication");}
                std::ifstream saved(export_file,std::ios::binary);
                std::string npy((std::istreambuf_iterator<char>(saved)),{});saved.close();
                require(npy.size()>10&&npy.substr(0,8)==std::string("\x93NUMPY\x01\x00",8),"invalid NPY signature");
                click(source,"export_map");await_status(source,"Export failed");
                std::ifstream again(export_file,std::ios::binary);
                require(std::string((std::istreambuf_iterator<char>(again)),{})==npy,"export overwrote map");
                require(draw(source)==rendered,"failed export changed preview");
                std::cout<<"JEV_NPY_EXPORTED task="<<task<<" bytes="<<npy.size()<<std::endl;

                std::ifstream fp(fixtures/"room.rgb",std::ios::binary);std::vector<uint8_t> photo(384*288*3);
                require(bool(fp.read(reinterpret_cast<char*>(photo.data()),photo.size())),"photo fixture missing");
                auto* fs=obs_data_create();
                obs_data_set_int(fs,"class_id",8);obs_data_set_int(fs,"density",20);obs_data_set_int(fs,"strength",100);obs_data_set_int(fs,"angle",0);
                auto* filter=obs_source_create_private("lll.sight.jeveration_map_filter","Scene Analysis acceptance",fs);obs_data_release(fs);
                require(filter,"scene analysis filter registration failed");
                obs_source_filter_add(source,filter);
                std::this_thread::sleep_for(100ms);drain_ui();
                auto effect=draw(source);
                require(effect.size()==512*512*4,"effect render missing");
                int max_delta=0;size_t opaque=0;
                for(int y=0;y<512;y++)for(int x=0;x<512;x++){
                    size_t i=size_t(y)*512+x;
                    if(y<64||y>=448){require(effect[i*4+3]==0,"effect bars not transparent");continue;}
                    const size_t j=size_t((2*(y-64)+1)*288/768)*384+(2*x+1)*384/1024;
                    bool keep=task!=1||numerical[j]==8;
                    require(effect[i*4+3]==(keep?255:0),"effect alpha differs");
                    if(keep)opaque++;
                    for(int c=0;c<3;c++){
                        float expected=keep?photo[j*3+c]:0;
                        if(task==2){const float a=1.f-std::exp(-numerical[j]*.2f);const float fog[]={.82f,.88f,.95f};expected=expected*(1-a)+255*fog[c]*a;}
                        if(task==3){const float gain=.5f+std::max(0.f,.70710678f*(numerical[j*3+1]+numerical[j*3+2]));expected=std::min(255.f,expected*gain);}
                        max_delta=std::max(max_delta,std::abs(int(effect[4*i+c])-int(std::lround(expected))));
                    }
                }
                require(opaque>0&&max_delta<=(task==1?0:1),"effect pixels differ");
                std::cout<<"JEV_STILL_EFFECT task="<<task<<" max_delta="<<max_delta<<" opaque="<<opaque<<std::endl;
                auto* settings=obs_source_get_settings(filter);
                if(task==1)obs_data_set_int(settings,"class_id",11);else obs_data_set_int(settings,"strength",0);
                obs_source_update(filter,settings);obs_data_release(settings);
                std::this_thread::sleep_for(100ms);drain_ui();
                auto adjusted=draw(source);
                require(adjusted!=effect&&adjusted.size()==effect.size(),"effect controls ignored");
                for(int y=0;y<512;y++)for(int x=0;x<512;x++){
                    size_t i=size_t(y)*512+x;
                    if(y<64||y>=448){require(adjusted[i*4+3]==0,"adjusted bars");continue;}
                    size_t j=size_t((2*(y-64)+1)*288/768)*384+(2*x+1)*384/1024;
                    bool keep=task!=1||numerical[j]==11;
                    require(adjusted[i*4+3]==(keep?255:0),"adjusted alpha");
                    for(int c=0;c<3;c++)require(adjusted[i*4+c]==(keep?photo[j*3+c]:0),"adjusted RGB");
                }
                {GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
                 require(read_map(source,v)&&v.sequence==sequence,"effect control triggered new analysis");}
                std::cout<<"JEV_STILL_CONTROL_REUSE task="<<task<<std::endl;
                obs_source_filter_remove(source,filter);obs_source_release(filter);
                require(draw(source)==rendered,"removing filter changed preview");
                if(std::string(item.name)=="seg"){
                    click(source,"generate");await_status(source,"Generating:");click(source,"cancel");await_status(source,"Cancelled");
                    require(draw(source)==rendered,"dense cancel lost last image");
                    change(source,"source_image","/nonexistent.png");click(source,"generate");await_status(source,"Generation failed");
                    require(draw(source)==rendered,"dense failure lost last image");
                    {GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
                     require(read_map(source,v)&&v.sequence==sequence,"failed analysis invalidated last good map");}
                    change(source,"source_image",(fixtures/"room_1.png").c_str());
                    std::cout<<"JEV_OBS_DENSE_RETENTION=1"<<std::endl;
                }
            }
            change(source,"mode","text");change(source,"seed","42");
            change(source,"prompt","a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration");
            click(source,"generate");await_status(source,"Image ready");
            std::this_thread::sleep_for(200ms);
            {GraphicsScope g;sight_still_map_view_v1 v{SIGHT_STILL_MAP_ABI_V1,sizeof(v)};
             require(!read_map(source,v),"successful generation retained obsolete map");}
            require(exact(draw(source),ref),"generation after analysis differs");
            auto missing=std::filesystem::path(config)/"no-map.npy";
            change(source,"export_path",missing.c_str());click(source,"export_map");
            require(!std::filesystem::exists(missing),"exported stale map after generation");
            std::cout<<"JEV_NPY_INVALIDATED=1"<<std::endl;

            auto* fallback=obs_source_create_private("lll.sight.jeveration_map_filter","Fallback test",nullptr);
            require(fallback,"fallback filter unavailable");
            obs_source_filter_add(source,fallback);
            std::this_thread::sleep_for(100ms);drain_ui();
            require(exact(draw(source),ref),"filter did not pass through absent map");
            obs_source_filter_remove(source,fallback);obs_source_release(fallback);
            std::cout<<"JEV_STILL_PASSTHROUGH=1"<<std::endl;
            std::cout<<"JEV_STILL_INVALIDATED=1"<<std::endl;
            obs_source_dec_showing(source);
        }
        if(bundled)std::cout<<"JEV_COMPLETE_BUNDLE_OK=1"<<std::endl;
        rc=0;
    }catch(const std::exception& e){std::cerr<<"JEV_OBS_FAILURE "<<e.what()<<std::endl;}
    if(source)obs_source_release(source);
    drain_ui();obs_shutdown();
    return rc;
}
