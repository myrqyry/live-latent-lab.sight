#pragma once
#include "audio_articulation.hpp"
#include <obs-module.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
namespace sight::live2d {
// One worker owns attachment and retirement; callback removal synchronizes
// with libobs's audio callback mutex. No retained PCM, allocation or source
// lookup in the capture callback. Timestamp and amplitude publish together.
class AudioTap {
    static int64_t now_ms(){
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    obs_source_t* source=nullptr;
    std::string uuid;
    std::atomic<uint64_t> sample{0};
    std::atomic<bool> collect{false};
    // Optional fixed ring; callback never blocks. Worker copies at most 80 ms.
    std::mutex pcm_mutex;
    std::array<float,7680> pcm{};
    size_t head=0,filled=0;
    int64_t pcm_time=0,last_analysis=0;
    unsigned sample_rate=0;
    sight::live2d::Articulation estimate{};
    static void capture(void* opaque,obs_source_t*,const audio_data* data,bool muted){
        auto& self=*static_cast<AudioTap*>(opaque);
        float rms=0;const float* strongest=nullptr;uint32_t count=0;
        if(!muted&&data&&data->frames){
            count=std::min(data->frames,8192u);
            for(unsigned plane=0;plane<MAX_AUDIO_CHANNELS;++plane){
                if(!data->data[plane])continue;
                const auto* values=reinterpret_cast<const float*>(data->data[plane]);
                double squares=0;
                for(uint32_t i=0;i<count;++i){
                    const float v=values[i];
                    if(std::isfinite(v)){const float bounded=std::clamp(v,-1.f,1.f);squares+=bounded*bounded;}
                }
                const auto plane_rms=float(std::sqrt(squares/count));
                if(!strongest||plane_rms>rms){rms=plane_rms;strongest=values;}
            }
        }
        const auto q=uint64_t(std::clamp(rms,0.f,1.f)*65535.f);
        const auto now=now_ms();
        self.sample.store((uint64_t(now)<<16)|q,std::memory_order_relaxed);
        if(self.collect.load(std::memory_order_relaxed)){
            std::unique_lock lock(self.pcm_mutex,std::try_to_lock);
            if(lock){
                if(!strongest||now-self.pcm_time>180){self.head=0;self.filled=0;}
                if(strongest)for(uint32_t i=0;i<count;++i){
                    const float v=strongest[i];
                    self.pcm[self.head]=std::isfinite(v)?std::clamp(v,-1.f,1.f):0.f;
                    self.head=(self.head+1)%self.pcm.size();self.filled=std::min(self.filled+1,self.pcm.size());
                }
                self.pcm_time=now;
            }
        }
    }
public:
    ~AudioTap(){detach();}
    void detach(){
        if(source){
            obs_source_remove_audio_capture_callback(source,capture,this);
            obs_source_release(source);source=nullptr;
        }
        uuid.clear();sample.store(0,std::memory_order_relaxed);
        collect=false;{std::lock_guard lock(pcm_mutex);head=filled=0;pcm_time=0;pcm.fill(0);}
        last_analysis=0;estimate={};sample_rate=0;
    }
    void sync(const std::string& desired,bool articulation){
        if(desired==uuid&&source&&!obs_source_removed(source)){
            if(collect.load()!=articulation){
                std::lock_guard lock(pcm_mutex);head=filled=0;pcm_time=0;pcm.fill(0);last_analysis=0;estimate={};collect=articulation;
            }
            return;
        }
        detach();
        if(desired.empty())return;
        auto* candidate=obs_get_source_by_uuid(desired.c_str());
        if(!candidate)return;
        if(obs_source_removed(candidate)||!(obs_source_get_output_flags(candidate)&OBS_SOURCE_AUDIO)){
            obs_source_release(candidate);return;
        }
        source=candidate;uuid=desired;
        obs_audio_info info{};if(obs_get_audio_info(&info))sample_rate=info.samples_per_sec;
        collect=articulation;
        obs_source_add_audio_capture_callback(source,capture,this);
    }
    sight::live2d::Articulation articulation(){
        if(!collect||!source||obs_source_muted(source)||obs_source_removed(source)||sample_rate<8000||sample_rate>96000)return {};
        if(level(1.f)<=0){estimate={};return {};}
        const auto now=now_ms();
        if(now-last_analysis<80)return estimate;
        last_analysis=now;
        std::array<float,7680> snapshot{};
        const size_t n=sample_rate*80/1000;
        {
            std::lock_guard lock(pcm_mutex);
            if(filled<n||now-pcm_time>180){estimate={};return {};}
            const auto start=(head+pcm.size()-n)%pcm.size();
            for(size_t i=0;i<n;++i)snapshot[i]=pcm[(start+i)%pcm.size()];
        }
        estimate=sight::live2d::analyze_articulation(std::span<const float>(snapshot.data(),n),sample_rate);
        return estimate;
    }
    float level(float gain)const{
        if(!source||obs_source_muted(source)||obs_source_removed(source))return 0;
        const auto packed=sample.load(std::memory_order_relaxed);
        const auto age=now_ms()-int64_t(packed>>16);
        if(!packed||age<0||age>180)return 0;
        const float rms=float(packed&65535u)/65535.f;
        return std::clamp((rms-.008f)*gain,0.f,1.f);
    }
};
}
