#pragma once
#include "object_tracks.hpp"
#include <optional>
#include <span>

namespace sight {
enum class RtmwPersonSelection { HighestConfidence, NearestCenter, LockSubject };

// Worker-owned, geometry-only single-subject continuity. This is not
// biometric re-identification and cannot disambiguate identical boxes.
class RtmwPersonSelector {
    static constexpr int64_t hold_ms=750, predict_ms=150;
    struct History {
        float cx,cy,w,h,vx,vy;
        int64_t at;
    };
    std::optional<History> last_;
    RtmwPersonSelection mode_=RtmwPersonSelection::HighestConfidence;
    static float center_x(const ObjectDetection& b){return b.x+b.w*.5f;}
    static float center_y(const ObjectDetection& b){return b.y+b.h*.5f;}
    static bool tie(float a,float b){return std::abs(a-b)<=1e-6f;}
public:
    void reset(){last_.reset();}
    std::optional<size_t> select(std::span<const ObjectDetection> candidates,int64_t now,
                                 RtmwPersonSelection mode)
    {
        now=std::max<int64_t>(now,0);
        if(mode_!=mode){reset();mode_=mode;}
        if(last_&&(now<last_->at||now-last_->at>=hold_ms))reset();
        std::optional<size_t> selected;
        float cost=0.f;
        for(size_t i=0;i<candidates.size();++i){
            const auto& box=candidates[i];
            if(box.label!="person"||!valid_object(box))continue;
            const float cx=center_x(box),cy=center_y(box);
            float current=0.f;
            if(last_){
                const auto& a=*last_;
                if(box.w<a.w*.5f||box.w>a.w*2.f||box.h<a.h*.5f||box.h>a.h*2.f)continue;
                const float elapsed=float(std::min(now-a.at,predict_ms));
                const float sx=std::clamp(.9f*std::max(a.w,box.w),.055f,.24f);
                const float sy=std::clamp(.55f*std::max(a.h,box.h),.06f,.25f);
                const float dx=(cx-a.cx-a.vx*elapsed)/sx,dy=(cy-a.cy-a.vy*elapsed)/sy;
                current=dx*dx+dy*dy;
                if(current>1.f)continue;
            }else if(mode!=RtmwPersonSelection::HighestConfidence){
                const float dx=cx-.5f,dy=cy-.5f;
                current=dx*dx+dy*dy;
            }
            if(!selected||(current<cost&&!tie(current,cost))||
               (tie(current,cost)&&box.score>candidates[*selected].score)){
                selected=i;cost=current;
            }
        }
        if(selected&&mode==RtmwPersonSelection::LockSubject){
            const auto& box=candidates[*selected];
            History next{center_x(box),center_y(box),box.w,box.h,0.f,0.f,now};
            if(last_&&now>last_->at){
                const auto& a=*last_;
                const float elapsed=float(now-a.at);
                next.vx=std::clamp((next.cx-a.cx)/elapsed,-.002f,.002f);
                next.vy=std::clamp((next.cy-a.cy)/elapsed,-.002f,.002f);
            }
            last_=next;
        }
        return selected;
    }
};
}
