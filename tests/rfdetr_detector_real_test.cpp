#include "core/rfdetr_detector.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
int main(int argc,char** argv) {
    if(argc!=6) return 2;
    std::ifstream input(argv[3],std::ios::binary);
    std::vector<uint8_t> frame((std::istreambuf_iterator<char>(input)),{});
    const auto w=unsigned(std::stoul(argv[4])),h=unsigned(std::stoul(argv[5]));
    if(frame.size()!=size_t(w)*h*4) return 3;
    sight::RfdetrDetector detector;
    if(detector.load(argv[1],"/nonexistent/rfdetr-labels",true)) return 4;
    if(const char* device=std::getenv("SIGHT_ONNX_DEVICE");device&&std::string_view(device)=="cpu"){
        if(detector.load(argv[1],argv[2],true)||detector.error().find("CUDA disabled")==std::string::npos||!detector.provider().empty())return 14;
        std::vector<sight::ObjectDetection> rejected;
        if(detector.detect(frame.data(),w,h,.5f,rejected)||!rejected.empty())return 15;
        std::cout<<"RFDETR_CPU_REFUSAL passed\n";return 0;
    }
    if(!detector.load(argv[1],argv[2],true)) {
        std::cerr<<detector.error()<<"\n"; return 5;
    }
    std::cout<<"Provider: "<<detector.provider()<<"\n";
    std::vector<sight::ObjectDetection> objects;
    if(detector.detect(nullptr,w,h,.5f,objects)||!objects.empty()) return 6;
    std::vector<double> samples;
    for(int i=0;i<26;++i){
        const auto t=std::chrono::steady_clock::now();
        if(!detector.detect(frame.data(),w,h,.5f,objects)){
            std::cerr<<detector.error()<<"\n";return 7;
        }
        if(i>=6)samples.push_back(std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-t).count());
    }
    bool dog=false,bike=false;
    for(const auto& d:objects){
        std::cout<<d.label<<" "<<d.score<<" "<<d.x<<","<<d.y<<","<<d.w<<","<<d.h<<"\n";
        if(!sight::valid_object(d))return 8;
        dog|=d.label=="dog";bike|=d.label=="bicycle";
    }
    if(!dog||!bike)return 9;
    sight::ObjectTracks tracks;
    tracks.step(objects);
    if(tracks.step(objects).size()<2)return 10;
    if(!detector.detect(frame.data(),w,h,1.f,objects)||!objects.empty())return 11;
    if(!detector.detect(frame.data(),w,h,.5f,objects,1)||objects.size()!=1)return 12;
    const auto winner=objects.front().label;
    const std::string wanted=winner=="dog"?"bicycle":"dog";
    if(detector.detect(frame.data(),w,h,.5f,objects,0)||!objects.empty())return 13;
    if(!detector.detect(frame.data(),w,h,.5f,objects,1,sight::parse_object_categories(1,wanted))||
       objects.size()!=1||objects.front().label!=wanted)return 14;
    if(!detector.detect(frame.data(),w,h,.5f,objects,1,sight::parse_object_categories(2,winner))||
       objects.size()!=1||objects.front().label==winner)return 15;
    if(detector.detect(frame.data(),w,h,.5f,objects,1,sight::parse_object_categories(1,""))||!objects.empty())return 16;
    std::cout<<"SIGHT_RFDETR_CATEGORY_BEFORE_CAP winner="<<winner<<" alternate="<<wanted<<" PASS=1\n";
    std::sort(samples.begin(),samples.end());
    std::cout<<"native full detector median "<<samples[10]<<" ms, p95 "<<samples[18]<<" ms\n";
    return 0;
}
