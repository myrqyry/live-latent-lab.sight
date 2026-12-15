#pragma once
#include "dense_motion.hpp"
#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>

namespace sight {
// Worker-owned adapter for the existing confidence-qualified DIS engine.
// Bound its resolution independently of the matte; never another capture.
class LocalMatteMotion {
    DenseMotion engine_;
    cv::Mat previous_,current_,a_,b_;
    uint64_t runs_=0,accepted_=0;
    unsigned max_edge_=160;
public:
    explicit LocalMatteMotion(unsigned max_edge=160):max_edge_(std::clamp(max_edge,96u,320u)){}
    uint64_t runs()const{return runs_;}
    uint64_t accepted()const{return accepted_;}
    bool operator()(const std::vector<uint8_t>&prev,const std::vector<uint8_t>&cur,
                    unsigned w,unsigned h,sight_flow_v1& flow){
        flow={};
        const size_t n=size_t(w)*h;
        if(w<32||h<32||w>1280||h>1280||prev.size()!=n*3||cur.size()!=n*3)return false;
        try{
            cv::cvtColor(cv::Mat(h,w,CV_8UC3,const_cast<uint8_t*>(prev.data())),previous_,cv::COLOR_RGB2GRAY);
            cv::cvtColor(cv::Mat(h,w,CV_8UC3,const_cast<uint8_t*>(cur.data())),current_,cv::COLOR_RGB2GRAY);
            const auto edge=std::max(w,h);
            ++runs_;
            bool ok=false;
            if(edge<=max_edge_)ok=engine_.estimate(previous_,current_,flow);
            else{
                cv::Size size(std::max(1u,w*max_edge_/edge),std::max(1u,h*max_edge_/edge));
                cv::resize(previous_,a_,size,0,0,cv::INTER_AREA);
                cv::resize(current_,b_,size,0,0,cv::INTER_AREA);
                ok=engine_.estimate(a_,b_,flow);
            }
            if(ok)++accepted_;
            return ok;
        }catch(const cv::Exception&){flow={};return false;}
    }
};
}
