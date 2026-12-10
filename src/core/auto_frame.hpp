#pragma once
// Detector-independent virtual camera. Normalized source coordinates;
// equal normalized crop width/height preserves the native source aspect.
// Inspired by the MIT obs-face-autoframe framing/motion separation; this
// implementation uses an exact critically damped step, not its polynomial.
#include "tasks_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
namespace sight {
struct FrameRect {float x=0,y=0,w=1,h=1;};
inline bool valid_subject(FrameRect r) {
    return std::isfinite(r.x)&&std::isfinite(r.y)&&std::isfinite(r.w)&&std::isfinite(r.h)&&
           r.x>=0&&r.y>=0&&r.w>=.001f&&r.h>=.001f&&r.x+r.w<=1.000001f&&r.y+r.h<=1.000001f;
}
inline std::optional<FrameRect> subject_bounds(std::span<const TrackedPoint> points) {
    float x=1,y=1,right=0,bottom=0;unsigned n=0;
    for(const auto& p:points) {
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.confidence)||
           p.confidence<.5f||p.confidence>1||p.x<0||p.x>1||p.y<0||p.y>1)continue;
        x=std::min(x,p.x);y=std::min(y,p.y);right=std::max(right,p.x);bottom=std::max(bottom,p.y);++n;
    }
    FrameRect r{x,y,right-x,bottom-y};
    return n>=3&&valid_subject(r)?std::optional<FrameRect>(r):std::nullopt;
}
struct AutoFrameConfig {
    float margin=.65f,max_zoom=2.5f,pan_seconds=.35f,zoom_seconds=.55f,dead_zone=.08f,hold_seconds=.75f;
    float area_scale=1,area_x=0,area_y=0,subject_x=0,subject_y=0;
    bool operator==(const AutoFrameConfig&) const=default;
};
// Presets change framing/motion only; callers retain area and composition.
inline std::optional<AutoFrameConfig> framing_preset(int preset) {
    switch(preset){
    case 1:return AutoFrameConfig{.25f,4,.22f,.35f,.04f,.6f};
    case 2:return AutoFrameConfig{1.1f,1.6f,.4f,.65f,.1f,.9f};
    case 3:return AutoFrameConfig{};
    case 4:return AutoFrameConfig{.65f,2.5f,.12f,.18f,.025f,.4f};
    case 5:return AutoFrameConfig{.65f,2.5f,.8f,1.1f,.1f,1.25f};
    default:return std::nullopt;
    }
}
class AutoFrame {
    struct Axis {
        double value,velocity=0;
        void step(double target,double seconds,double dt) {
            if(seconds<=0){value=target;velocity=0;return;}
            if(dt<=0)return;
            const double omega=2/seconds,delta=value-target,t=(velocity+omega*delta)*dt;
            const double decay=std::exp(-omega*dt);
            const double next=target+(delta+t)*decay;
            velocity=(velocity-omega*t)*decay;
            if((target-value)*(target-next)<0){value=target;velocity=0;}else value=next;
        }
        void constrain(double lo,double hi) {
            const auto clamped=std::clamp(value,lo,hi);
            if(clamped!=value){value=clamped;velocity=0;}
        }
    };
    Axis x_{.5},y_{.5},width_{1};
    double gx_=.5,gy_=.5,gw_=1,missing_=0;
    std::optional<AutoFrameConfig> previous_;
    bool tracking_=false,holding_=false,seen_subject_=false;
    static float bounded(float x,float lo,float hi,float fallback) {
        return std::isfinite(x)?std::clamp(x,lo,hi):fallback;
    }
public:
    void reset(){*this=AutoFrame{};}
    bool tracking() const{return tracking_;}
    bool holding() const{return holding_;}
    FrameRect step(std::optional<FrameRect> subject,float elapsed,AutoFrameConfig c) {
        c.margin=bounded(c.margin,0,2,.65f);
        c.max_zoom=bounded(c.max_zoom,1,8,2.5f);
        c.pan_seconds=bounded(c.pan_seconds,0,2,.35f);
        c.zoom_seconds=bounded(c.zoom_seconds,0,2,.55f);
        c.dead_zone=bounded(c.dead_zone,0,.5f,.08f);
        c.hold_seconds=bounded(c.hold_seconds,0,5,.75f);
        c.area_scale=bounded(c.area_scale,.25f,1,1);
        c.area_x=bounded(c.area_x,-1,1,0);
        c.area_y=bounded(c.area_y,-1,1,0);
        c.subject_x=bounded(c.subject_x,-.5f,.5f,0);
        c.subject_y=bounded(c.subject_y,-.5f,.5f,0);
        const double extent=c.area_scale;
        const double ax=(1-extent)*(1+c.area_x)/2,ay=(1-extent)*(1+c.area_y)/2;
        const double minimum=extent/c.max_zoom;
        // Ignore subjects wholly outside the allowed region; partial subjects
        // are framed using only their visible intersection.
        if(subject&&valid_subject(*subject)){
            const auto b=*subject;
            const double x=std::max(ax,double(b.x)),y=std::max(ay,double(b.y));
            const double w=std::min(ax+extent,double(b.x)+b.w)-x;
            const double h=std::min(ay+extent,double(b.y)+b.h)-y;
            if(w>=.001&&h>=.001)subject=FrameRect{float(x),float(y),float(w),float(h)};
            else subject.reset();
        }
        const bool changed=!previous_||*previous_!=c;
        previous_=c;
        const double dt=bounded(elapsed,0,10,0);
        const double spring_dt=std::min(dt,.1);
        if(subject&&valid_subject(*subject)){
            const bool regained=missing_>0;missing_=0;
            const auto b=*subject;
            const double size=std::clamp(double(std::max(b.w,b.h))*(1+2*c.margin),minimum,extent);
            const double tx=std::clamp(double(b.x+b.w*.5f)-c.subject_x*size,ax+size/2,ax+extent-size/2);
            const double ty=std::clamp(double(b.y+b.h*.5f)-c.subject_y*size,ay+size/2,ay+extent-size/2);
            if(changed||regained||std::abs(tx-gx_)>gw_*c.dead_zone)gx_=tx;
            if(changed||regained||std::abs(ty-gy_)>gw_*c.dead_zone)gy_=ty;
            if(changed||regained||std::abs(size-gw_)>gw_*c.dead_zone)gw_=size;
        }else{
            missing_+=dt;
            if(!seen_subject_||missing_>c.hold_seconds){gx_=ax+extent/2;gy_=ay+extent/2;gw_=extent;}
        }
        tracking_=subject&&valid_subject(*subject);
        seen_subject_|=tracking_;
        holding_=seen_subject_&&!tracking_&&missing_<=c.hold_seconds;
        // Changes to limits must constrain even while holding the last crop.
        gw_=std::clamp(gw_,minimum,extent);
        width_.step(gw_,c.zoom_seconds,spring_dt);
        width_.constrain(minimum,extent);
        const auto half=width_.value/2;
        x_.step(gx_,c.pan_seconds,spring_dt);y_.step(gy_,c.pan_seconds,spring_dt);
        x_.constrain(ax+half,ax+extent-half);y_.constrain(ay+half,ay+extent-half);
        return {float(x_.value-half),float(y_.value-half),float(width_.value),float(width_.value)};
    }
};
}
