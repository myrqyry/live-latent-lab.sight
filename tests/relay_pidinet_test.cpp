#include "core/relay_edge_processor.hpp"
#include "core/onnx_pidinet_processor.hpp"
#include "core/onnx_teed_processor.hpp"
#include <iostream>
#include <vector>
#include <cmath>
int main(int argc,char**argv){
    if(argc!=4)return 2;
    lll::RelayEdgeProcessor phone,teed;
    if(!phone.load(argv[1],argv[2],[]{return false;},3)||!teed.load(argv[1],argv[3],[]{return false;}))return 3;
    lll::OnnxPidiNetProcessor local;lll::OnnxTeedProcessor local_teed;
    if(!local.load(argv[2])||!local_teed.load(argv[3]))return 4;
    for(unsigned side:{128,256}){
        std::vector<uint8_t> rgb(side*side*3),bgr(rgb.size()),a,b;
        for(unsigned y=0;y<side;y++)for(unsigned x=0;x<side;x++){
            size_t i=(y*side+x)*3;rgb[i]=(x*3+y*2)%256;rgb[i+1]=x>side/3&&y>side/3?255:0;rgb[i+2]=(x^y)%256;
            bgr[i]=rgb[i+2];bgr[i+1]=rgb[i+1];bgr[i+2]=rgb[i];
        }
        for(unsigned safe:{0,1}){
            if(!local.estimate(bgr.data(),side,side,safe,a)||!phone.estimate(rgb.data(),side,side,safe,b)){std::cerr<<"PiDiNet "<<phone.last_error()<<"\n";return 5;}
            if(a.size()!=b.size()||a.empty())return 6;
            int maximum=0;double total=0;size_t far=0;
            for(size_t i=0;i<a.size();++i){int d=std::abs(int(a[i])-int(b[i]));maximum=std::max(maximum,d);total+=d;far+=d>2;}
            std::cout<<"PiDiNet "<<side<<" safe="<<safe<<" max="<<maximum<<" mean="<<total/a.size()<<" far="<<far<<"\n";
            if(total/a.size()>.5||(!safe&&maximum>2)||(safe&&far>0.01*a.size()))return 7;
            if(!local_teed.estimate(rgb.data(),side,side,0,a)||!teed.estimate(rgb.data(),side,side,0,b)||a!=b){std::cerr<<"TEED "<<teed.last_error()<<"\n";return 8;}
        }
        if(phone.estimate(rgb.data(),side,side,2,b))return 9;
    }
    std::cout<<"4 PiDiNet + 4 interleaved TEED real model parity PASS\n";
}
