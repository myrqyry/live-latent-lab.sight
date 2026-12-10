#pragma once
#include <chrono>
#include <cstdint>
#include <optional>
namespace sight {
// Worker-owned hysteresis; unknown timing cannot establish pressure.
class RenderPressureCadence {
public:
    using Clock=std::chrono::steady_clock;
    void reset(){active_=false;below_.reset();}
    bool observe(std::optional<double> percent,Clock::time_point now){
        if(!percent){reset();return false;}
        if(*percent>=90.){active_=true;below_.reset();}
        else if(active_){
            if(*percent<=80.){
                if(!below_)below_=now;
                if(now-*below_>=std::chrono::milliseconds(500))reset();
            }else below_.reset();
        }
        return active_;
    }
private:
    bool active_=false;
    std::optional<Clock::time_point> below_;
};
// Recent missed-frame evidence, not a lifetime percentage. Never treat a
// counter reset, idle output or sampling gap as fresh pressure.
struct FrameCounters { uint32_t total=0, missed=0; };
class FrameMissPressure {
public:
    using Clock=std::chrono::steady_clock;
    void reset(){previous_.reset();}
    std::optional<double> observe(FrameCounters current,Clock::time_point now){
        auto prior=previous_;auto then=at_;previous_=current;at_=now;
        if(!prior||now<=then||now-then>std::chrono::seconds(2)||
           current.total<=prior->total||current.missed<prior->missed)return std::nullopt;
        const auto total=current.total-prior->total, missed=current.missed-prior->missed;
        if(missed>total)return std::nullopt;
        return missed?100.:0.; // binary pressure evidence in the governor's domain
    }
private:
    std::optional<FrameCounters> previous_;
    Clock::time_point at_{};
};
inline std::optional<double> merge_pressure(std::optional<double> a,std::optional<double> b){
    if(!a)return b;
    if(!b)return a;
    return *a>*b?a:b;
}
// Neural capture governor: conservative single-step cap, independent of source FPS.
class NeuralPressureGovernor {
public:
    using Clock=std::chrono::steady_clock;
    void reset(){cap_=0;since_.reset();last_.reset();}
    int observe(std::optional<double> percent,Clock::time_point now){
        if(!percent){reset();return 0;}
        if(last_&&(now<*last_||now-*last_>std::chrono::seconds(2)))since_.reset();
        last_=now;
        const bool qualifying=cap_?*percent<=80.:*percent>=90.;
        if(!qualifying)since_.reset();
        else {
            if(!since_)since_=now;
            if(now-*since_ >= (cap_?std::chrono::seconds(10):std::chrono::seconds(3))){
                cap_=cap_?0:10;since_.reset();
            }
        }
        return cap_;
    }
private:
    int cap_=0;
    std::optional<Clock::time_point> since_,last_;
};
// One lower supported proxy tier, bounded by the requested edge and source.
inline uint32_t adaptive_neural_edge(uint32_t requested,uint32_t source,bool pressured,uint32_t short_edge=0){
    const uint32_t edge=requested&&requested<source?requested:source;
    if(!pressured||edge<=320)return edge;
    const uint32_t lower=edge>1280?1280:edge>960?960:edge>640?640:320;
    if(short_edge&&uint64_t(short_edge)*lower/source<33)return edge;
    return lower;
}
inline int combine_inference_limits(int manual,int automatic){
    if(!manual)return automatic;
    if(!automatic)return manual;
    return manual<automatic?manual:automatic;
}
}
