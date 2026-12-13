#include "core/temporal_denoise.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <cassert>
#include <cstring>
using namespace std::chrono_literals;
int main(){
    {

    cv::Mat patch(3,3,CV_8UC4,cv::Scalar(100,120,140,255));
    const cv::Vec4b old(120,100,160,255);
    auto clipped=sight::clip_temporal_history(patch,1,1,old,1.5f);
    auto distance=[](cv::Vec3f a,cv::Vec3f b){return cv::norm(a-b);};
    cv::Vec3f center(100,120,140),history(120,100,160);
    if(distance(clipped,center)>6||distance(clipped,center)>=distance(history,center)*.25)return 20;
    if(distance(sight::clip_temporal_history(patch,1,1,old,0),history)>1e-5)return 21;
    patch.at<cv::Vec4b>(0,0)={255,0,255,0};
    if(distance(sight::clip_temporal_history(patch,1,1,old,1.5f),clipped)>1e-5)return 22;
    if(distance(sight::clip_temporal_history(patch,0,1,cv::Vec4b(100,120,140,255),1.5f),center)>1e-5)return 23;
    for(int y=0;y<3;y++)for(int x=0;x<3;x++)patch.at<cv::Vec4b>(y,x)={uint8_t(80+20*x),uint8_t(100+20*x),uint8_t(120+20*x),255};
    cv::Vec4b inlier(110,130,150,255);
    if(distance(sight::clip_temporal_history(patch,1,1,inlier,1.5f),cv::Vec3f(110,130,150))>1e-4)return 24;
    std::cout<<"TEMPORAL_VARIANCE_PASS ghost_distance="<<distance(clipped,center)<<" original="<<distance(history,center)<<"\n";
    }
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
    // Equal-luminance chroma ghost on textured imagery: compare the
    // complete temporal worker with and without variance clipping.
    sight::TemporalDenoise legacy,clipped;
    auto tint=clean.clone();
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){
        auto& p=tint.at<cv::Vec4b>(y,x);p[0]+=12;p[2]-=12;
    }
    std::vector<uint8_t> old_out,new_out;
    cfg={.strength=.85f,.tolerance=32.f,.variance_sigma=0.f};
    if(!legacy.process(tint,now,1,1,cfg,old_out))return 14;
    if(!legacy.process(clean,now+33ms,1,1,cfg,old_out))return 15;
    cfg.variance_sigma=1.5f;
    if(!clipped.process(tint,now,1,1,cfg,new_out))return 16;
    if(!clipped.process(clean,now+33ms,1,1,cfg,new_out))return 17;
    double old_ghost=0,new_ghost=0;
    for(size_t i=0;i<old_out.size();i+=4){
        old_ghost+=std::abs(int(old_out[i])-int(old_out[i+2]));
        new_ghost+=std::abs(int(new_out[i])-int(new_out[i+2]));
        if(new_out[i+3]!=255)return 18;
    }
    std::cout<<"TEMPORAL_CHROMA_GHOST old="<<old_ghost<<" clipped="<<new_ghost<<"\n";
    if(old_ghost<1000||new_ghost>old_ghost*.5||clipped.reused_pixels()<w*h/10)return 19;
    std::cout<<"TEMPORAL_DENOISE_PASS\n";
}
