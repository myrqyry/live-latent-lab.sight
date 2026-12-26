#include "core/relay_edge_processor.hpp"
#include "core/onnx_teed_processor.hpp"
#include <cassert>
#include <iostream>
#include <vector>
int main(int argc,char**argv){
    if(argc!=3)return 2;
    lll::RelayEdgeProcessor remote;
    assert(remote.load(argv[1],argv[2],[]{return false;}));
    lll::OnnxTeedProcessor local;assert(local.load(argv[2]));
    for(unsigned side:{128,256}){
        std::vector<uint8_t> rgb(side*side*3),a,b;
        for(unsigned y=0;y<side;y++)for(unsigned x=0;x<side;x++){
            size_t i=(y*side+x)*3;rgb[i]=(x*3+y*2)%256;rgb[i+1]=x>side/3&&y>side/3?255:0;rgb[i+2]=(x^y)%256;
        }
        for(unsigned steps:{0,3}){
            assert(local.estimate(rgb.data(),side,side,steps,a));
            if(!remote.estimate(rgb.data(),side,side,steps,b)){std::cerr<<"side="<<side<<" steps="<<steps<<" "<<remote.last_error()<<"\n";return 5;}
            assert(a==b);
        }
        assert(!remote.estimate(rgb.data(),side,side,11,b));
        assert(remote.estimate(rgb.data(),side,side,0,b));
        // An invalid request must not poison the next valid inference.
        assert(remote.load(argv[1],argv[2],[]{return false;}));
    }
    std::cout<<"SIGHT_RELAY_TEED 4 byte-exact frames PASS\n";
}
