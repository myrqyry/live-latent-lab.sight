#include "core/temporal_denoise.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <cassert>
#include <cstring>
using namespace std::chrono_literals;
int main(){
    constexpr int w=320,h=192;
    cv::RNG rng(7);
    cv::Mat gray(h,w,CV_8U),clean;
    rng.fill(gray,cv::RNG::UNIFORM,35,220);
    cv::GaussianBlur(gray,gray,{5,5},1);
    cv::cvtColor(gray,clean,cv::COLOR_GRAY2RGBA);
    auto noisy=[&](const cv::Mat& src){
        cv::Mat out=src.clone();
        for(int y=0;y<h;++y)for(int x=0;x<w;++x){
            auto& p=out.at<cv::Vec4b>(y,x);
            int n=rng.uniform(-9,10);
            for(int c=0;c<3;++c)p[c]=cv::saturate_cast<uint8_t>(int(p[c])+n);
        }
        return out;
    };
    auto error=[&](const cv::Mat& image,const cv::Mat& ref){
        double sum=0;
        for(int y=20;y<h-20;++y)for(int x=20;x<w-20;++x){
            double a=int(image.at<cv::Vec4b>(y,x)[0])-ref.at<cv::Vec4b>(y,x)[0];sum+=a*a;
        }
        return sum;
    };
    sight::TemporalDenoise filter;
    sight::TemporalDenoise::Settings cfg{.strength=.85f,.tolerance=32.f};
    std::vector<uint8_t> result;
    auto now=std::chrono::steady_clock::now();
    auto run=[&](const cv::Mat& m,uint64_t epoch=1,uint64_t binding=1){
        now+=33ms;
        return filter.process(m,now,epoch,binding,cfg,result);
    };
    auto exact=[&](const cv::Mat& m){return result.size()==m.total()*4&&
        std::memcmp(result.data(),m.data,result.size())==0;};
    auto first=noisy(clean);
    if(!run(first)||!exact(first))return 1;
    double before=0,after=0;
    for(int frame=1;frame<=8;++frame){
        cv::Mat moved;
        cv::Mat M=(cv::Mat_<double>(2,3)<<1,0,frame*2,0,1,frame);
        cv::warpAffine(clean,moved,M,clean.size(),cv::INTER_LINEAR,cv::BORDER_REFLECT);
        auto sample=noisy(moved);
        if(!run(sample))return 2;
        before+=error(sample,moved);
        after+=error(cv::Mat(h,w,CV_8UC4,result.data()),moved);
    }
    std::cout<<"TEMPORAL_MOTION mse_ratio="<<after/before<<" reused="<<filter.reused_pixels()<<"\n";
    if(after>=before*.88||filter.reused_pixels()<w*h/10)return 3;
    auto stable=noisy(clean);
    if(!run(stable))return 12;
    const auto preserved=result;
    if(!run(stable)||result!=preserved)return 13;
    // Scene change, settings and binding changes, time gaps, alpha and zero-strength.
    cv::Mat cut(h,w,CV_8UC4,cv::Scalar(210,30,50,255));
    if(!run(cut)||!exact(cut))return 4;
    if(!run(first,2)||!exact(first))return 5;
    if(!run(noisy(clean),2))return 6;
    if(!run(first,2,2)||!exact(first))return 7;
    now+=500ms;if(!run(first,2,2)||!exact(first))return 8;
    auto alpha=noisy(clean);alpha.at<cv::Vec4b>(80,80)[3]=128;
    if(!run(alpha,2,2)||result[(80*w+80)*4+3]!=128||
       std::memcmp(&result[(80*w+80)*4],&alpha.at<cv::Vec4b>(80,80),4))return 9;
    cfg.strength=0;if(!run(first,2,2)||!exact(first))return 10;
    cfg.strength=.85f;if(!run(first,2,2)||!exact(first))return 11;
    std::cout<<"TEMPORAL_DENOISE_PASS\n";
}
