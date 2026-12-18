#pragma once
// Port of Forma's bounded acoustic vowel estimate (not speech recognition).
#include "face_parameters.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <span>
#include <string_view>
namespace sight::live2d {
enum class Vowel {None,A,I,U,E,O};
struct Articulation {
    Vowel shape=Vowel::None;
    float weight=0;
    // An analyzer emits a single vowel; the worker smoother emits a mixture.
    std::optional<std::array<float,5>> mixture;
};
inline float vowel_weight(const Articulation& a,Vowel vowel){
    const auto i=static_cast<unsigned>(vowel);
    if(i<1||i>5)return 0;
    const float value=a.mixture?(*a.mixture)[i-1]:a.shape==vowel?a.weight:0.f;
    return std::isfinite(value)?std::clamp(value,0.f,1.f):0.f;
}
// Observe only fresh PCM analysis windows, not repeated render/worker ticks.
class VowelHysteresis {
    Articulation accepted{};
    Vowel candidate=Vowel::None;
    float last_rms=0;
public:
    void reset(){accepted={};candidate=Vowel::None;last_rms=0;}
    Articulation observe(Articulation raw,float rms){
        if(!std::isfinite(rms)||rms<0||vowel_weight(raw,raw.shape)<=0){
            reset();return {};
        }
        const bool jump=std::abs(rms-last_rms)>=.12f;
        last_rms=rms;
        if(accepted.shape==Vowel::None||raw.shape==accepted.shape||raw.shape==candidate||jump){
            accepted=raw;candidate=Vowel::None;
        }else{
            candidate=raw.shape;
            // Hold the accepted shape but follow the latest opening.
            accepted.weight=raw.weight;
        }
        return accepted;
    }
};
class VowelSmoother {
    std::array<float,5> weights{};
public:
    void reset(){weights.fill(0);}
    Articulation step(const Articulation& target,float dt){
        if(std::isfinite(dt)&&dt>0){
            // Attack and release are per channel; normalize only if their
            // combined intensity would exceed the rig's unit envelope.
            float sum=0;
            for(unsigned i=0;i<weights.size();++i){
                const float goal=vowel_weight(target,static_cast<Vowel>(i+1));
                const float alpha=-std::expm1(-dt/(goal>weights[i]?.035f:.090f));
                weights[i]+=alpha*(goal-weights[i]);
                if(goal==0&&weights[i]<.001f)weights[i]=0;
                sum+=weights[i];
            }
            if(sum>1)for(auto& w:weights)w/=sum;
        }
        Articulation result;result.mixture=weights;
        for(unsigned i=0;i<weights.size();++i)if(weights[i]>result.weight){
            result.shape=static_cast<Vowel>(i+1);result.weight=weights[i];
        }
        return result;
    }
};
inline Articulation analyze_articulation(std::span<const float> pcm,unsigned rate){
    if(rate<8000||rate>96000||pcm.size()<rate/25||pcm.size()>7680)return {};
    double energy=0;size_t crossings=0;
    std::array<float,7680> windowed{};
    float previous=0;
    constexpr float pi=3.14159265358979323846f;
    for(size_t i=0;i<pcm.size();++i){
        const float v=pcm[i];if(!std::isfinite(v))return {};
        energy+=double(v)*v;
        if(i&&((v>=0)!=(previous>=0)))++crossings;
        windowed[i]=(v-.88f*previous)*(.5f-.5f*std::cos(2*pi*i/(pcm.size()-1)));
        previous=v;
    }
    const float rms=std::sqrt(energy/pcm.size());
    if(rms<.012f)return {};
    const float opening=std::clamp((20*std::log10(rms)+46)/43,.15f,.86f);
    if(double(crossings)/(pcm.size()-1)>.24)return {Vowel::I,std::min(.28f,opening)};
    auto peak=[&](unsigned from,unsigned to){
        double best=-1;unsigned freq=from;
        for(unsigned hz=from;hz<=to;hz+=100){
            const double coeff=2*std::cos(2*pi*hz/rate);
            double a=0,b=0;
            for(size_t i=0;i<pcm.size();++i){const auto x=windowed[i]+coeff*a-b;b=a;a=x;}
            const auto power=a*a+b*b-coeff*a*b;
            if(power>best){best=power;freq=hz;}
        }
        return freq;
    };
    const auto first=peak(300,1000),second=peak(1100,3000);
    return {first>=650?(second>=1550?Vowel::A:Vowel::O):
        second>=2250?Vowel::E:second<=1550?Vowel::U:Vowel::I,opening};
}
inline Values articulation_parameters(Articulation a,const std::vector<Parameter>& rig,
                                      const std::vector<std::string>& lips){
    Values out;
    constexpr std::array<std::string_view,6> ids{"","ParamA","ParamI","ParamU","ParamE","ParamO"};
    for(const auto& p:rig){
        const auto it=std::find(ids.begin()+1,ids.end(),p.id);
        if(it==ids.end()||std::find(lips.begin(),lips.end(),p.id)!=lips.end()||
           !std::isfinite(p.minimum)||!std::isfinite(p.neutral)||!std::isfinite(p.maximum)||
           p.minimum>p.neutral||p.neutral>p.maximum)continue;
        const float w=vowel_weight(a,static_cast<Vowel>(it-ids.begin()));
        out.emplace(p.id,p.neutral+w*(p.maximum-p.neutral));
    }
    return out;
}
}
