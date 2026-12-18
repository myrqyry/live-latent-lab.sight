#pragma once
#include "micro_person_presence.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace sight::micro {
using PresenceInput=std::array<int8_t,96*96>;

// Bounded center-crop nearest-neighbor sampling; no frame-sized allocation.
// Input is top-down RGBA8, alpha ignored; output is grayscale minus 128.
inline bool prepare_presence_rgba(const uint8_t* bytes,size_t size,
        unsigned w,unsigned h,size_t pitch,PresenceInput& out) {
    if(!bytes||!w||!h||w>8192||h>8192||pitch<size_t(w)*4||
        pitch>size/h)return false;
    const unsigned side=std::min(w,h),left=(w-side)/2,top=(h-side)/2;
    for(unsigned y=0;y<96;++y)for(unsigned x=0;x<96;++x){
        const unsigned sx=left+((2*x+1)*side)/192,sy=top+((2*y+1)*side)/192;
        const auto* p=bytes+size_t(sy)*pitch+size_t(sx)*4;
        const int gray=(77*p[0]+150*p[1]+29*p[2]+128)>>8;
        out[y*96+x]=static_cast<int8_t>(gray-128);
    }
    return true;
}
struct PresenceResult {
    PresenceScores scores{};
    uint64_t sequence=0;
    std::chrono::steady_clock::time_point captured{};
};

// start/stop/invalidate belong to a serialized owner outside render callbacks.
// submit/latest use try-lock, never wait for inference or retain mapped pixels.
class PresenceWorker {
public:
    using Clock=std::chrono::steady_clock;
private:
    struct Job { PresenceInput input{}; uint64_t sequence=0,generation=0; Clock::time_point captured{}; };
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    bool running_=false,failed_=false;
    uint64_t generation_=0,last_sequence_=0;
    Clock::time_point last_submit_{};
    std::optional<Job> pending_;
    std::optional<PresenceResult> result_;
    void run() {
        PersonPresence model;
        if(!model.initialize()){
            std::lock_guard<std::mutex> lock(mutex_);
            failed_=true;pending_.reset();result_.reset();return;
        }
        for(;;){
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock,[&]{return !running_||pending_.has_value();});
                if(!running_)return;
                job=*pending_;pending_.reset();
            }
            PresenceScores scores;
            const bool ok=model.classify(job.input.data(),job.input.size(),scores);
            std::lock_guard<std::mutex> lock(mutex_);
            if(!ok){failed_=true;pending_.reset();result_.reset();return;}
            if(running_&&job.generation==generation_&&job.sequence==last_sequence_)
                result_=PresenceResult{scores,job.sequence,job.captured};
        }
    }
public:
    PresenceWorker()=default;
    PresenceWorker(const PresenceWorker&)=delete;
    PresenceWorker& operator=(const PresenceWorker&)=delete;
    ~PresenceWorker(){stop();}
    bool start(){
        std::lock_guard<std::mutex> lock(mutex_);
        if(running_||thread_.joinable())return false;
        running_=true;failed_=false;++generation_;last_sequence_=0;last_submit_={};
        // Called outside OBS callbacks; roll back on thread creation failure.
        try {thread_=std::thread([this]{run();});}
        catch(...) {running_=false;return false;}
        return true;
    }
    bool submit(const uint8_t* bytes,size_t size,unsigned w,unsigned h,size_t pitch,
                uint64_t sequence,Clock::time_point captured){
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        if(!lock||!running_||failed_||!sequence||sequence<=last_sequence_)return false;
        const auto now=Clock::now();
        if(captured>now||now-captured>std::chrono::milliseconds(500)||
           (last_sequence_&&now-last_submit_<std::chrono::milliseconds(100)))return false;
        Job job;
        if(!prepare_presence_rgba(bytes,size,w,h,pitch,job.input))return false;
        job.sequence=sequence;job.generation=generation_;job.captured=captured;
        pending_=job;last_sequence_=sequence;last_submit_=now;result_.reset();
        cv_.notify_one();return true;
    }
    std::optional<PresenceResult> latest(std::chrono::milliseconds max_age){
        std::unique_lock<std::mutex> lock(mutex_,std::try_to_lock);
        if(!lock||!running_||failed_||!result_||max_age.count()<=0||
           Clock::now()-result_->captured>max_age)return std::nullopt;
        return result_;
    }
    void invalidate(){
        std::lock_guard<std::mutex> lock(mutex_);
        ++generation_;pending_.reset();result_.reset();last_sequence_=0;last_submit_={};
    }
    void stop(){
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_=false;++generation_;pending_.reset();result_.reset();
        }
        cv_.notify_all();
        if(thread_.joinable())thread_.join();
    }
};
}
