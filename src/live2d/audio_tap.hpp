#pragma once
#include "audio_articulation.hpp"
#include "../runtime/weak-audio-tap.hpp"
#include <memory>
#include <thread>
#include <obs-module.h>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
namespace sight::live2d {
// One worker owns attachment and retirement; callback removal synchronizes
// with libobs's audio callback mutex. No dynamic allocation or source
// lookup in the capture callback; optional PCM uses a bounded fixed ring.
// Timestamp and amplitude publish together.
class AudioTap {
    static int64_t now_ms(){
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    starter::runtime::WeakAudioTap binding;
    using SourceRef=std::unique_ptr<obs_source_t,decltype(&obs_source_release)>;
    SourceRef source_ref()const{return SourceRef(binding.lock_source(),obs_source_release);}
    std::string uuid;
    std::atomic<uint64_t> sample{0};
    std::atomic<bool> collect{false};
    // Optional fixed ring; callback never blocks. Worker copies at most 80 ms.
    std::mutex pcm_mutex;
    std::array<float,7680> pcm{};
    size_t head=0,filled=0;
    int64_t pcm_time=0,last_analysis=0;
    uint64_t pcm_revision=0,analyzed_revision=0;
    unsigned sample_rate=0;
    sight::live2d::Articulation estimate{};
    VowelSmoother smoother;
    VowelHysteresis hysteresis;
    int64_t last_smoothing=0;
    bool muted_reset=false;
    void reset_estimate(){
        estimate={};last_analysis=0;smoother.reset();hysteresis.reset();analyzed_revision=0;last_smoothing=0;
    }
    Articulation smooth(int64_t now){
        const auto elapsed=last_smoothing?now-last_smoothing:33;
        if(elapsed<0||elapsed>180)smoother.reset();
        last_smoothing=now;
        return smoother.step(estimate,elapsed<0||elapsed>180?.033f:float(elapsed)*.001f);
    }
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
                self.pcm_time=now;++self.pcm_revision;
            }
        }
    }
public:
    ~AudioTap(){detach();}
    void detach(){
        // Worker only. Keep context until the callback is quiescent.
        while(!binding.detach())std::this_thread::sleep_for(std::chrono::milliseconds(1));
        uuid.clear();sample.store(0,std::memory_order_relaxed);
        collect=false;{std::lock_guard lock(pcm_mutex);head=filled=0;pcm_time=0;pcm.fill(0);}
        reset_estimate();muted_reset=false;sample_rate=0;
    }
    void sync(const std::string& desired,bool articulation){
        auto current=source_ref();
        if(desired==uuid&&current&&!binding.removed()&&!obs_source_removed(current.get())){
            if(collect.load()!=articulation){
                std::lock_guard lock(pcm_mutex);head=filled=0;pcm_time=0;pcm.fill(0);reset_estimate();muted_reset=false;collect=articulation;
            }
            return;
        }
        current.reset();
        detach();
        if(desired.empty())return;
        SourceRef candidate(obs_get_source_by_uuid(desired.c_str()),obs_source_release);
        if(!candidate)return;
        if(obs_source_removed(candidate.get())||!(obs_source_get_output_flags(candidate.get())&OBS_SOURCE_AUDIO))return;
        uuid=desired;
        obs_audio_info info{};if(obs_get_audio_info(&info))sample_rate=info.samples_per_sec;
        collect=articulation;
        if(!binding.attach(candidate.get(),capture,this))detach();
    }
    sight::live2d::Articulation articulation(){
        auto source=source_ref();
        if(!collect||!source||binding.removed()||obs_source_removed(source.get())||sample_rate<8000||sample_rate>96000){
            reset_estimate();return {};
        }
        if(obs_source_muted(source.get())){
            if(!muted_reset){
                std::lock_guard lock(pcm_mutex);
                head=filled=0;pcm_time=0;sample.store(0,std::memory_order_relaxed);
                muted_reset=true;
            }
            reset_estimate();return {};
        }
        muted_reset=false;
        const auto now=now_ms();
        if(level(1.f)<=0){
            estimate={};last_analysis=0;hysteresis.reset();
            return smooth(now);
        }
        if(!last_analysis||now-last_analysis>=80){
            last_analysis=now;
            std::array<float,7680> snapshot{};
            const size_t n=sample_rate*80/1000;
            bool ready=false,fresh=false;
            {
                std::lock_guard lock(pcm_mutex);
                if(filled>=n&&now-pcm_time<=180){
                    ready=true;fresh=pcm_revision!=analyzed_revision;
                    if(fresh){
                        const auto start=(head+pcm.size()-n)%pcm.size();
                        for(size_t i=0;i<n;++i)snapshot[i]=pcm[(start+i)%pcm.size()];
                        analyzed_revision=pcm_revision;
                    }
                }
            }
            if(!ready){estimate={};hysteresis.reset();}
            else if(fresh){
                double energy=0;
                for(size_t i=0;i<n;++i)energy+=double(snapshot[i])*snapshot[i];
                estimate=hysteresis.observe(analyze_articulation(std::span<const float>(snapshot.data(),n),sample_rate),
                                           float(std::sqrt(energy/n)));
            }
        }
        return smooth(now);
    }
    float level(float gain)const{
        auto source=source_ref();
        if(!source||binding.removed()||obs_source_muted(source.get())||obs_source_removed(source.get()))return 0;
        const auto packed=sample.load(std::memory_order_relaxed);
        const auto age=now_ms()-int64_t(packed>>16);
        if(!packed||age<0||age>180)return 0;
        const float rms=float(packed&65535u)/65535.f;
        return std::clamp((rms-.008f)*gain,0.f,1.f);
    }
};
}
