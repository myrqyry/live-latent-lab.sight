#include "engines/jeveration_native.hpp"
#include "engines/jeveration_image_io.hpp"
#include "engines/jeveration_tasks.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>
using namespace lll::engines::jeveration;
static void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main(int argc,char**argv){
 try{
    const std::string cap="A fluffy white Samoyed puppy smiling in a field of yellow flowers on a sunny afternoon.";
    require(task_for_mode("hed")==EditTask::edge&&task_for_mode("depth")==EditTask::depth&&task_for_mode("colorize")==EditTask::colorize&&task_for_mode("style")==EditTask::style&&!task_for_mode("text")&&!task_for_mode("unknown"),"mode mapping");
    auto edge=edit_texts(EditTask::edge,cap);
    require(edge.instruction=="Generate an image that follows this soft edge map. "+cap&&edge.decoder_text==cap,"edge template");
    auto depth=edit_texts(EditTask::depth,cap);
    require(depth.instruction=="Generate an image with this depth map. "+cap&&depth.decoder_text==cap,"depth template");
    auto color=edit_texts(EditTask::colorize,"");
    require(color.instruction=="Colorize this black-and-white photo."&&color.decoder_text==color.instruction,"color template");
    auto style=edit_texts(EditTask::style,cap);
    require(style.instruction=="Edit the image: "+cap&&style.decoder_text==cap,"style template");
    bool rejected=false;try{edit_texts(EditTask::edge," ");}catch(const std::exception&){rejected=true;}
    require(rejected,"empty caption accepted");
    rejected=false;try{edit_texts(static_cast<EditTask>(0),cap);}catch(const std::exception&){rejected=true;}
    require(rejected,"invalid task accepted");
    require(condition_source_rgb(EditTask::colorize,{255,0,0,0,255,0,0,0,255,42,42,42})==std::vector<uint8_t>({76,76,76,150,150,150,29,29,29,42,42,42}),"colorization luminance conversion");
    require(condition_source_rgb(EditTask::style,{255,0,0})==std::vector<uint8_t>({255,0,0}),"style source changed");
    require(condition_source_rgb(EditTask::edge,{42,42,42})==std::vector<uint8_t>({42,42,42}),"edge source changed");
    rejected=false;try{condition_source_rgb(EditTask::colorize,{1,2});}catch(const std::exception&){rejected=true;}
    require(rejected,"partial RGB pixel accepted");
    if(argc==1)return 0;
    require(argc==3,"cache and work required");
    std::filesystem::path root=argv[1],work=argv[2];
    auto model=root/"687b4fe9993ade3525b54056708406152333bd27";
    NativeEngine engine;require(engine.initialize(model),"model initialization failed");
    for(auto [task,name,caption]:{std::tuple{EditTask::edge,"hed",cap},std::tuple{EditTask::depth,"depth",std::string("A stack of pancakes with blueberries and syrup on a plate.")},std::tuple{EditTask::colorize,"colorize",std::string("")}}){
        auto texts=edit_texts(task,caption);
        EditRequest edit{{root/"style-transfer-v1/backbone",root/"style-transfer-v1/vision",root/"style-transfer-v1/decoder"},read_source_rgb(work/(std::string(name)+".png")),texts.instruction,texts.decoder_text,task};
        int completed=0;auto start=std::chrono::steady_clock::now();
        auto result=engine.generate_edit(edit,42,{},[&](int n,int total){require(total==14,"stage total");completed=n;});
        if(result.status!=Status::success)throw std::runtime_error(result.error);
        require(completed==14&&result.rgb.size()==512*512*3&&result.codes.size()==128,"incomplete output");
        require(std::all_of(result.codes.begin(),result.codes.end(),[](auto v){return v>=0&&v<8192;}),"bad codes");
        auto [low,high]=std::minmax_element(result.rgb.begin(),result.rgb.end());require(*high-*low>50,"degenerate image");
        std::ofstream f(work/(std::string(name)+"-output.rgb"),std::ios::binary);
        f.write(reinterpret_cast<const char*>(result.rgb.data()),result.rgb.size());require(bool(f),"write failed");
        std::ofstream c(work/(std::string(name)+"-codes.bin"),std::ios::binary);
        c.write(reinterpret_cast<const char*>(result.codes.data()),result.codes.size()*8);require(bool(c),"write codes failed");
        std::cout<<"TASK_OK "<<name<<" ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<std::endl;
        edit.task=static_cast<EditTask>(0);require(engine.generate_edit(edit,42).status==Status::error,"invalid task generated");
    }
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
