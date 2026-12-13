#include "core/camera_geometry.hpp"
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <iostream>
using namespace sight;
int main(){
    CameraProfile p;
    std::istringstream good("SIGHT_CAMERA_V1 320 192 240 242 159.5 95.5 -0.28 0.08 0.001 -0.002 0");
    if(!read_camera_profile(good,p))return 1;
    auto unchanged=p;
    for(auto bad:{"SIGHT_CAMERA_V1 0 192 240 242 159 95 0 0 0 0 0",
        "SIGHT_CAMERA_V1 320 192 nan 242 159 95 0 0 0 0 0",
        "SIGHT_CAMERA_V1 320 192 240 242 159 95 0 0 0 0 0 extra",
        "SIGHT_CAMERA_V1 320 192 240 242 159 95 -10 0 0 0 0"}){
        std::istringstream stream(bad);
        if(read_camera_profile(stream,p)||p.fx!=unchanged.fx)return 2;
    }
    cv::Mat image(192,320,CV_8UC4);
    cv::RNG rng(7);rng.fill(image,cv::RNG::UNIFORM,0,255);
    LensCorrector lens;
    cv::Mat out;
    if(!lens.process(image,p,0,1,out)||cv::norm(image,out,cv::NORM_INF)!=0)return 3;
    if(!lens.process(image,p,1,1,out)||cv::norm(image,out,cv::NORM_INF)==0)return 4;
    cv::Mat expected;
    cv::undistort(image,expected,p.matrix(image.size()),p.distortion(),p.matrix(image.size()));
    if(cv::norm(out,expected,cv::NORM_INF)>8)return 5;
    cv::Mat wrong(200,320,CV_8UC4,cv::Scalar::all(100));
    if(lens.process(wrong,p,1,1,out))return 6;
    constexpr int w=320,h=192,d=12;
    cv::Mat l(h,w,CV_8UC1);rng.fill(l,cv::RNG::UNIFORM,0,255);
    cv::GaussianBlur(l,l,{3,3},.7);
    cv::Mat r,M=(cv::Mat_<double>(2,3)<<1,0,-d,0,1,0);cv::warpAffine(l,r,M,l.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT);
    cv::Mat a,b,pair;cv::cvtColor(l,a,cv::COLOR_GRAY2RGBA);cv::cvtColor(r,b,cv::COLOR_GRAY2RGBA);cv::hconcat(a,b,pair);
    StereoDepth stereo;StereoDepth::Settings cfg;cfg.search=64;cfg.focal_px=240;cfg.baseline_m=.1;cfg.near_m=1;cfg.far_m=3;cfg.metric=true;
    if(!stereo.process(pair,cfg,out))return 7;
    auto result=out(cv::Rect(110,20,140,150));auto mask=out(cv::Rect(w+110,20,140,150));
    const auto mean=cv::mean(result)[0],valid=cv::mean(mask)[0];
    std::cout<<"STEREO_METRIC expected=2m intensity="<<mean<<" valid="<<valid<<"\n";
    if(std::abs(mean-127.5)>8||valid<245||stereo.valid_pixels()<w*h/3)return 8;
    cfg.metric=false;
    if(!stereo.process(pair,cfg,out)||std::abs(cv::mean(out(cv::Rect(110,20,140,150)))[0]-255.*d/64)>5)return 9;
    pair.setTo(cv::Scalar(90,90,90,255));
    if(!stereo.process(pair,cfg,out)||stereo.valid_pixels()!=0||cv::mean(out)[0]!=0)return 10;
    cfg.metric=true;cfg.baseline_m=0;if(stereo.process(pair,cfg,out))return 11;
    std::cout<<"CAMERA_GEOMETRY_PASS\n";
}
