#pragma once
#include "common/image-utils.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <algorithm>

namespace sight::sd {
enum class TransitionCurve { Linear=0,Smoothstep=1,EaseIn=2,EaseOut=3 };
struct TransitionTiming {
    TransitionCurve prompt_curve=TransitionCurve::Linear,seed_curve=TransitionCurve::Linear;
    int seed_frames=-1; // -1 inherits the existing prompt duration
    bool operator==(const TransitionTiming& b)const{return prompt_curve==b.prompt_curve&&seed_curve==b.seed_curve&&seed_frames==b.seed_frames;}
};
inline float transition_curve(float t,TransitionCurve curve){
    switch(curve){
    case TransitionCurve::Smoothstep:return t*t*(3.f-2.f*t);
    case TransitionCurve::EaseIn:return t*t;
    case TransitionCurve::EaseOut:return t*(2.f-t);
    default:return t;
    }
}
struct AnimationValues {
    TransformParams transform{};
    float denoise=.35f,control_strength=.65f;
    std::string prompt;
    std::string prompt_anchor;
    float prompt_blend=0.f;
    std::string prompt_target;
    int64_t seed=-1,seed_target=-1;
    float seed_blend=0.f;
};
class AnimationSchedule {
    struct Key {uint64_t frame;float value;};
    enum Field {Zoom,PanX,PanY,Rotation,Denoise,Control,Count};
    std::array<std::vector<Key>,Count> tracks_;
    std::vector<std::pair<uint64_t,std::string>> prompts_;
    std::vector<std::pair<uint64_t,int64_t>> seeds_;
    static std::string_view trim(std::string_view x){
        auto a=x.find_first_not_of(" \t\r");
        if(a==x.npos)return {};
        return x.substr(a,x.find_last_not_of(" \t\r")-a+1);
    }
    template<class T>static bool number(std::string_view x,T&v){
        x=trim(x);if(x.empty())return false;
        auto r=std::from_chars(x.data(),x.data()+x.size(),v);
        return r.ec==std::errc{}&&r.ptr==x.data()+x.size();
    }
    template<class F>static bool lines(std::string_view input,F fn,std::string&error){
        if(input.size()>65536){error="Schedule exceeds 64 KiB";return false;}
        size_t line=0;
        while(!input.empty()){
            ++line;
            auto end=input.find('\n');auto row=trim(input.substr(0,end));
            if(end==input.npos)input={};else input.remove_prefix(end+1);
            if(row.empty()||row.front()=='#')continue;
            auto colon=row.find(':');uint64_t frame=0;
            if(colon==row.npos||!number(row.substr(0,colon),frame)||frame>1000000||
               !fn(frame,trim(row.substr(colon+1)))){
                error="Invalid schedule line "+std::to_string(line)+": "+std::string(row.substr(0,120));return false;
            }
        }
        return true;
    }
    static float sample(const std::vector<Key>&keys,uint64_t frame,float base){
        if(keys.empty())return base;
        auto next=std::upper_bound(keys.begin(),keys.end(),frame,[](uint64_t f,const Key&k){return f<k.frame;});
        if(next==keys.begin()){
            if(frame==0)return base;
            return float(base+(next->value-base)*(double(frame)/next->frame));
        }
        const auto&prev=*(next-1);
        if(next==keys.end())return prev.value;
        return float(prev.value+(next->value-prev.value)*(double(frame-prev.frame)/double(next->frame-prev.frame)));
    }
    static bool blend_text(std::string_view p){
        // The pinned SD1.x parser interprets these as attention/control
        // syntax. Do not silently alter nested emphasis or model directives.
        return !trim(p).empty()&&p.find_first_of("()[]\\<>")==p.npos&&p.find("BREAK")==p.npos;
    }
    static std::string weight(float w){
        char out[32];
        auto r=std::to_chars(out,out+sizeof(out),w,std::chars_format::fixed,6);
        return std::string(out,r.ptr);
    }
public:
    bool has_prompts()const{return !prompts_.empty();}
    bool has_seeds()const{return !seeds_.empty();}
    bool can_blend(std::string_view base)const{
        if(prompts_.empty())return true;
        if(prompts_.front().first!=0&&!blend_text(base))return false;
        return std::all_of(prompts_.begin(),prompts_.end(),
            [](const auto&k){return blend_text(k.second);});
    }
    bool parse(std::string_view motion,std::string_view prompts,std::string&error,std::string_view seeds={}){
        AnimationSchedule candidate;error.clear();
        constexpr std::array<std::string_view,Count> names={"zoom","pan_x","pan_y","rotation","denoise","control"};
        constexpr std::array<float,Count> lo={.9f,-100,-100,-15,0,0},hi={1.1f,100,100,15,1,1};
        if(!lines(motion,[&](uint64_t frame,std::string_view row){
            if(row.empty())return false;
            while(!row.empty()){
                auto comma=row.find(',');auto entry=trim(row.substr(0,comma));auto eq=entry.find('=');
                if(eq==entry.npos)return false;
                auto it=std::find(names.begin(),names.end(),trim(entry.substr(0,eq)));
                float val=0;if(it==names.end()||!number(entry.substr(eq+1),val)||!std::isfinite(val))return false;
                size_t index=it-names.begin();
                auto&track=candidate.tracks_[index];
                if(val<lo[index]||val>hi[index]||(!track.empty()&&track.back().frame>=frame))return false;
                track.push_back({frame,val});
                if(comma==row.npos)break;
                row.remove_prefix(comma+1);if(trim(row).empty())return false;
            }
            return true;
        },error))return false;
        if(!lines(prompts,[&](uint64_t frame,std::string_view row){
            if(row.empty()||(!candidate.prompts_.empty()&&candidate.prompts_.back().first>=frame))return false;
            candidate.prompts_.emplace_back(frame,std::string(row));return true;
        },error))return false;
        if(!lines(seeds,[&](uint64_t frame,std::string_view row){
            int64_t seed=0;
            if(!number(row,seed)||seed<0||(!candidate.seeds_.empty()&&candidate.seeds_.back().first>=frame))return false;
            candidate.seeds_.emplace_back(frame,seed);return true;
        },error))return false;
        *this=std::move(candidate);return true;
    }
    AnimationValues evaluate(uint64_t frame,AnimationValues base,std::string_view prompt,uint64_t blend_frames=0,bool tensor=false,int64_t initial_seed=-1,TransitionTiming timing={})const{
        auto&t=base.transform;
        t.zoom_factor=sample(tracks_[Zoom],frame,t.zoom_factor);
        t.pan_x=sample(tracks_[PanX],frame,t.pan_x);t.pan_y=sample(tracks_[PanY],frame,t.pan_y);
        t.rotation_deg=sample(tracks_[Rotation],frame,t.rotation_deg);
        base.denoise=sample(tracks_[Denoise],frame,base.denoise);
        base.control_strength=sample(tracks_[Control],frame,base.control_strength);
        base.prompt=prompt;
        auto next=std::upper_bound(prompts_.begin(),prompts_.end(),frame,[](uint64_t f,const auto&k){return f<k.first;});
        uint64_t previous_frame=0;
        if(next!=prompts_.begin()){
            base.prompt=(next-1)->second;
            previous_frame=(next-1)->first;
        }
        base.prompt_anchor=base.prompt;
        base.prompt_blend=0.f;base.prompt_target.clear();
        if(blend_frames&&next!=prompts_.end()&&base.prompt!=next->second&&
           blend_text(base.prompt)&&blend_text(next->second)){
            const auto start=next->first-std::min(blend_frames,next->first-previous_frame);
            if(frame>start&&frame<next->first){
                const float t=transition_curve(float(double(frame-start)/double(next->first-start)),timing.prompt_curve);
                if(tensor)base.prompt_target=next->second;
                else base.prompt="("+base.prompt+":"+weight(1.f-t)+"), ("+next->second+":"+weight(t)+")";
                base.prompt_blend=t;
            }
        }
        base.seed=initial_seed;base.seed_target=-1;base.seed_blend=0.f;
        auto snext=std::upper_bound(seeds_.begin(),seeds_.end(),frame,[](uint64_t f,const auto& k){return f<k.first;});
        uint64_t sprevious=0;
        if(snext!=seeds_.begin()){base.seed=(snext-1)->second;sprevious=(snext-1)->first;}
        const uint64_t seed_frames=timing.seed_frames<0?blend_frames:uint64_t(timing.seed_frames);
        if(tensor&&seed_frames&&snext!=seeds_.end()&&base.seed>=0&&base.seed!=snext->second){
            const auto start=snext->first-std::min(seed_frames,snext->first-sprevious);
            if(frame>start&&frame<snext->first){
                base.seed_target=snext->second;
                base.seed_blend=transition_curve(float(double(frame-start)/double(snext->first-start)),timing.seed_curve);
            }
        }
        return base;
    }
};
}
