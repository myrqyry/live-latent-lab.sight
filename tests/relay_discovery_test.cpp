#include "core/relay_edge_processor.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

int main(int argc,char**argv)
{
    if(argc!=4)return 2;
    const std::string mode=argv[3];
    lll::RelayEdgeProcessor processor;
    if(!processor.load(argv[1],argv[2],[]{return false;}))return 3;
    std::vector<uint8_t> rgb(8*8*3,0),gray(8*8,77);
    if(mode=="mismatch"){
        if(processor.estimate(rgb.data(),8,8,0,gray)||
           processor.last_error().find("task/model unavailable")==std::string::npos)return 4;
        if(gray!=std::vector<uint8_t>(64,77))return 5;
        return 0;
    }
    if(mode=="retry"){
        if(processor.estimate(rgb.data(),8,8,0,gray))return 6;
        if(gray!=std::vector<uint8_t>(64,77))return 7;
        std::this_thread::sleep_for(std::chrono::milliseconds(550));
    }
    for(int i=0;i<2;i++){
        if(!processor.estimate(rgb.data(),8,8,0,gray)){
            std::cerr<<processor.last_error()<<"\n";return 8;
        }
        if(gray.size()!=64)return 9;
        for(size_t j=0;j<gray.size();j++)if(gray[j]!=j)return 10;
    }
    return 0;
}
