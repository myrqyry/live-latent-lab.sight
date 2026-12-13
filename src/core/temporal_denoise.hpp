#pragma once
#include "dense_motion.hpp"
#include "temporal_variance.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
namespace sight {
// Owned by one preprocessing worker. Never changes current-frame geometry;
// backward flow only addresses previous frames, with local color/alpha vetoes.
class TemporalDenoise {
public:
    struct Settings {float strength=.75f,tolerance=24.f,variance_sigma=0.f;};
    using Clock=std::chrono::steady_clock;
private:
    DenseMotion flow_;
    cv::Mat raw_,history_,gray_,current_gray_,grid_,field_,map_,warped_raw_,warped_history_;
    Clock::time_point when_{};
    uint64_t epoch_=0,binding_=0;
    size_t reused_=0;
public:
    size_t reused_pixels()const noexcept{return reused_;}
    void reset(){
        raw_.release();history_.release();gray_.release();current_gray_.release();
        grid_.release();field_.release();map_.release();warped_raw_.release();warped_history_.release();
        when_={};epoch_=binding_=0;reused_=0;
    }
    bool process(const cv::Mat& current,Clock::time_point now,uint64_t epoch,uint64_t binding,
                 Settings s,std::vector<uint8_t>& result){
        if(current.empty()||current.type()!=CV_8UC4||current.cols<8||current.rows<8||
           current.cols>8192||current.rows>8192||!std::isfinite(s.strength)||!std::isfinite(s.tolerance)||!std::isfinite(s.variance_sigma)){
            reset();return false;
        }
        const size_t previous_reused=reused_;
        reused_=0;
        try{
            result.resize(current.total()*4);
            cv::Mat output(current.size(),CV_8UC4,result.data());
            current.copyTo(output);
            // Bound the history and mapping workspaces; unsupported large
            // frames or extremely narrow analysis geometry stay exactly dry.
            const int max_edge=std::max(current.cols,current.rows);
            const double scale=std::min(1.,320./max_edge);
            const cv::Size size(int(std::round(current.cols*scale)),int(std::round(current.rows*scale)));
            if(s.strength<=0||current.total()>3840u*2160u||size.width<32||size.height<32||!binding){
                reset();return true;
            }
            cv::Mat small;
            cv::resize(current,small,size,0,0,cv::INTER_AREA);
            cv::cvtColor(small,current_gray_,cv::COLOR_RGBA2GRAY);
            sight_flow_v1 motion{};
            const bool consecutive=epoch_==epoch&&binding_==binding&&raw_.size()==current.size()&&
                now>when_&&now-when_<=std::chrono::milliseconds(250);
            // Repeated captures of the same pixels are not independent
            // noise samples. Retain the previous result, not another blend.
            if(consecutive&&cv::norm(raw_,current,cv::NORM_INF)==0.){
                history_.copyTo(output);when_=now;reused_=previous_reused;return true;
            }
            if(consecutive&&flow_.estimate(gray_,current_gray_,motion)){
                grid_.create(SIGHT_FLOW_HEIGHT,SIGHT_FLOW_WIDTH,CV_32FC3);
                for(unsigned y=0;y<SIGHT_FLOW_HEIGHT;++y)for(unsigned x=0;x<SIGHT_FLOW_WIDTH;++x){
                    auto cell=motion.cells[y*SIGHT_FLOW_WIDTH+x];
                    float c=cell.confidence>=.5f?cell.confidence:0.f;
                    grid_.at<cv::Vec3f>(y,x)={cell.dx*c,cell.dy*c,c};
                }
                cv::resize(grid_,field_,current.size(),0,0,cv::INTER_LINEAR);
                map_.create(current.size(),CV_32FC2);
                for(int y=0;y<current.rows;++y){
                    auto* m=map_.ptr<cv::Vec2f>(y);const auto* f=field_.ptr<cv::Vec3f>(y);
                    for(int x=0;x<current.cols;++x){
                        const float c=f[x][2];
                        m[x]=c>=.5f?cv::Vec2f(x+f[x][0]*current.cols/c,y+f[x][1]*current.rows/c):cv::Vec2f(-1,-1);
                    }
                }
                cv::remap(raw_,warped_raw_,map_,cv::Mat(),cv::INTER_LINEAR,cv::BORDER_CONSTANT);
                cv::remap(history_,warped_history_,map_,cv::Mat(),cv::INTER_LINEAR,cv::BORDER_CONSTANT);
                const float strength=std::clamp(s.strength,0.f,.95f),tolerance=std::clamp(s.tolerance,6.f,64.f);
                for(int y=0;y<current.rows;++y){
                    auto* dst=output.ptr<cv::Vec4b>(y);
                    const auto* a=current.ptr<cv::Vec4b>(y);
                    const auto* b=warped_raw_.ptr<cv::Vec4b>(y);
                    const auto* h=warped_history_.ptr<cv::Vec4b>(y);
                    const auto* f=field_.ptr<cv::Vec3f>(y);
                    for(int x=0;x<current.cols;++x){
                        // Never mix a previous transparent/occluded pixel into
                        // a foreground edge. The accumulated history is also
                        // bounded against current RGB, not only previous raw.
                        if(f[x][2]<.5f||a[x][3]!=255||b[x][3]!=255||h[x][3]!=255)continue;
                        int residual=0,history_residual=0;
                        for(int k=0;k<3;++k){
                            residual=std::max(residual,std::abs(int(a[x][k])-int(b[x][k])));
                            history_residual=std::max(history_residual,std::abs(int(a[x][k])-int(h[x][k])));
                        }
                        if(residual>=tolerance||history_residual>=tolerance)continue;
                        const float weight=strength*f[x][2]*(1.f-std::max(residual,history_residual)/tolerance);
                        if(weight<=.02f)continue;
                        if(s.variance_sigma>0){
                            const auto clipped=clip_temporal_history(current,x,y,h[x],std::clamp(s.variance_sigma,.5f,3.f));
                            for(int k=0;k<3;++k){
                                // Clipping may move toward a neighborhood mean
                                // different from the center. Retain the existing
                                // maximum per-channel history deviation.
                                const float value=std::clamp(clipped[k],a[x][k]-tolerance,a[x][k]+tolerance);
                                dst[x][k]=cv::saturate_cast<uint8_t>(a[x][k]*(1.f-weight)+value*weight);
                            }
                        }else{
                            for(int k=0;k<3;++k)dst[x][k]=cv::saturate_cast<uint8_t>(a[x][k]*(1.f-weight)+h[x][k]*weight);
                        }
                        ++reused_;
                    }
                }
            }
            current.copyTo(raw_);output.copyTo(history_);std::swap(gray_,current_gray_);
            when_=now;epoch_=epoch;binding_=binding;
            return true;
        }catch(const cv::Exception&){reset();return false;}
    }
};
}
