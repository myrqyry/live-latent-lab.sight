#pragma once
#include "common/image-utils.hpp"
#include "core/preprocessors_processor.hpp"
#include <cstdint>
#include <vector>
#include <string_view>
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace sight::sd {
inline bool valid_feedback_size(uint32_t w,uint32_t h){
    return w>=64&&h>=64&&w<=1024&&h<=1024&&w%64==0&&h%64==0;
}
inline int64_t feedback_seed(int64_t base,uint64_t frame,uint32_t stride){
    return int64_t((uint64_t(base)+frame*uint64_t(stride))&uint64_t(INT64_MAX));
}
class Feedback {
    uint32_t w_=0,h_=0;
    std::vector<uint8_t> rgba_;
public:
    void reset(){rgba_.clear();w_=h_=0;}
    bool accept(const std::vector<uint8_t>&pixels,uint32_t w,uint32_t h,uint32_t channels){
        if(!valid_feedback_size(w,h)||(channels!=3&&channels!=4)||pixels.size()!=size_t(w)*h*channels)return false;
        rgba_.resize(size_t(w)*h*4);
        for(size_t i=0;i<size_t(w)*h;++i){
            for(unsigned c=0;c<3;++c)rgba_[i*4+c]=pixels[i*channels+c];
            rgba_[i*4+3]=255;
        }
        w_=w;h_=h;return true;
    }
    const std::vector<uint8_t>&rgba()const{return rgba_;}
    std::vector<uint8_t> init_rgb(uint32_t w,uint32_t h,const TransformParams&t)const{
        if(w!=w_||h!=h_||rgba_.empty()||
           !std::isfinite(t.zoom_factor)||t.zoom_factor<.9f||t.zoom_factor>1.1f||
           !std::isfinite(t.pan_x)||std::abs(t.pan_x)>100||
           !std::isfinite(t.pan_y)||std::abs(t.pan_y)>100||
           !std::isfinite(t.rotation_deg)||std::abs(t.rotation_deg)>15)return {};
        std::vector<uint8_t> rgb(size_t(w)*h*3);
        if(t.zoom_factor==1.f&&t.pan_x==0.f&&t.pan_y==0.f&&t.rotation_deg==0.f){
            lll::convert_rgba_to_rgb(rgba_.data(),rgb.data(),size_t(w)*h);
        }else{
            std::vector<uint8_t> transformed(rgba_.size());
            if(!transform_image(rgba_.data(),rgba_.size(),w,h,transformed.data(),transformed.size(),t))return {};
            lll::convert_rgba_to_rgb(transformed.data(),rgb.data(),size_t(w)*h);
        }
        return rgb;
    }
};
struct EdgeGuideSettings {
    float mix=.5f,high=100.f,low=50.f;
    int radius=2;
    bool valid() const noexcept {
        return std::isfinite(mix)&&mix>=0&&mix<=1&&std::isfinite(high)&&
            std::isfinite(low)&&low>=1&&low<=high&&high<=1443&&radius>=0&&radius<=16;
    }
};
// Reuse the public OpenCV preprocessing path, not the private legacy
// factory. Thin and dilated maps describe the same original image.
class NativeEdgeGuide {
    cv::Mat gray_,thin_,wide_,mixed_;
public:
    void release_workspace(){gray_.release();thin_.release();wide_.release();mixed_.release();}
    bool make(const std::vector<uint8_t>&rgb,uint32_t w,uint32_t h,
              const EdgeGuideSettings&settings,std::vector<uint8_t>&guide){
        if(&rgb==&guide)return false;
        guide.clear();
        if(!valid_feedback_size(w,h)||rgb.size()!=size_t(w)*h*3||!settings.valid())return false;
        try {
            cv::Mat image(int(h),int(w),CV_8UC3,const_cast<uint8_t*>(rgb.data()));
            cv::cvtColor(image,gray_,cv::COLOR_RGB2GRAY);
            cv::Canny(gray_,thin_,settings.low,settings.high);
            const cv::Mat* result=&thin_;
            if(settings.mix>0&&settings.radius>0){
                const int size=settings.radius*2+1;
                cv::dilate(thin_,wide_,cv::getStructuringElement(cv::MORPH_ELLIPSE,{size,size}));
                if(settings.mix==1)result=&wide_;
                else {
                    mixed_.create(int(h),int(w),CV_8UC1);
                    for(uint32_t y=0;y<h;++y){
                        const auto*a=thin_.ptr<uint8_t>(int(y));
                        const auto*b=wide_.ptr<uint8_t>(int(y));
                        auto*dst=mixed_.ptr<uint8_t>(int(y));
                        for(uint32_t x=0;x<w;++x)dst[x]=uint8_t(std::lround(a[x]*(1.f-settings.mix)+b[x]*settings.mix));
                    }
                    result=&mixed_;
                }
            }
            guide.resize(rgb.size());
            for(uint32_t y=0;y<h;++y){
                const auto*row=result->ptr<uint8_t>(int(y));
                for(uint32_t x=0;x<w;++x)
                    for(unsigned c=0;c<3;++c)guide[(size_t(y)*w+x)*3+c]=row[x];
            }
            return true;
        }catch(const cv::Exception&){guide.clear();return false;}
    }
};
inline bool make_native_guide(const std::vector<uint8_t>&rgb,uint32_t w,uint32_t h,
                              std::string_view mode,std::vector<uint8_t>&guide){
    guide.clear();
    if(!valid_feedback_size(w,h)||rgb.size()!=size_t(w)*h*3||
       (mode!="canny"&&mode!="tile"))return false;
    std::vector<uint8_t> rgba(size_t(w)*h*4),out;
    lll::convert_rgb_to_rgba(rgb.data(),rgba.data(),size_t(w)*h);
    if(!preprocessors::process_rgba(rgba.data(),w,h,w*4,mode,{},out)||
       out.size()!=rgba.size())return false;
    guide.resize(rgb.size());
    lll::convert_rgba_to_rgb(out.data(),guide.data(),size_t(w)*h);
    return true;
}
}
