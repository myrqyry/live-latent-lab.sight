#pragma once
// Latest-only, independent-frame SD1/TAESD stream. Worker threads only.
// Not MLVC bitstreams, not an inter-plugin ABI or a network format.
#include "core/sd_latent_core.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
namespace sight::sdlatent {
struct Identity {
    std::array<uint8_t,32> model{},vae{};
    bool operator==(const Identity&) const=default;
    bool valid()const{return model!=std::array<uint8_t,32>{}&&vae!=std::array<uint8_t,32>{};}
};
struct Frame {
    sight_sd_latent_meta_v1 meta{};
    uint64_t capture_ns=0,ready_ns=0;
    bool generated=false;
    std::vector<float> values;
};
struct Read {std::shared_ptr<const Frame> frame;bool reset=false,skipped=false,closed=false;};
namespace detail {
struct State {
    const Identity id;
    const uint64_t stream;
    std::mutex mutex;
    std::shared_ptr<const Frame> latest;
    bool closed=false;
    uint64_t demand=0,revision=0,last_epoch=0,last_capture=0;
    const std::vector<std::string> dependencies;
    State(Identity i,uint64_t s,std::vector<std::string> deps):id(i),stream(s),dependencies(std::move(deps)){}
};
inline bool name_ok(std::string_view n){
    return !n.empty()&&n.size()<=96&&std::all_of(n.begin(),n.end(),[](unsigned char c){return c>=32&&c!=127;});
}
inline bool geometry(uint32_t w,uint32_t h){return w>=8&&w<=128&&h>=8&&h<=128&&w%8==0&&h%8==0;}
}
class Registry;
class Publisher {
    friend class Registry;
    std::shared_ptr<detail::State> s_;
    explicit Publisher(std::shared_ptr<detail::State> s):s_(std::move(s)){}
public:
    Publisher(const Publisher&)=delete;Publisher& operator=(const Publisher&)=delete;
    ~Publisher(){std::lock_guard l(s_->mutex);s_->closed=true;s_->latest.reset();}
    uint64_t stream()const{return s_->stream;}
    std::shared_ptr<const Frame> snapshot()const{std::lock_guard l(s_->mutex);return s_->closed?nullptr:s_->latest;}
    uint64_t last_demand()const{std::lock_guard l(s_->mutex);return s_->demand;}
    void invalidate(){std::lock_guard l(s_->mutex);if(s_->latest){s_->latest.reset();++s_->revision;}}
    bool push(uint64_t epoch,uint64_t sequence,uint32_t w,uint32_t h,uint64_t capture_ns,std::vector<float> v,uint64_t ready_ns=0,bool generated=false){
        if(!ready_ns)ready_ns=capture_ns;
        if(ready_ns<capture_ns||(!generated&&ready_ns!=capture_ns))return false;
        if(!epoch||!sequence||!detail::geometry(w,h)||v.size()!=size_t(w)*h*4||
           !std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x)&&std::abs(x)<=64.f;}))return false;
        Frame f;f.meta.version=1;f.meta.width=w;f.meta.height=h;f.meta.stream=s_->stream;
        f.meta.epoch=epoch;f.meta.sequence=sequence;f.capture_ns=capture_ns;f.ready_ns=ready_ns;f.generated=generated;f.values=std::move(v);
        std::copy(s_->id.model.begin(),s_->id.model.end(),f.meta.model);
        std::copy(s_->id.vae.begin(),s_->id.vae.end(),f.meta.vae);
        auto next=std::make_shared<const Frame>(std::move(f));
        std::lock_guard l(s_->mutex);
        if(s_->closed)return false;
        if(const auto& old=s_->latest){
            const auto&m=old->meta;
            if(epoch<m.epoch||capture_ns<old->capture_ns)return false;
            if(epoch==m.epoch){
                if(sequence<=m.sequence||w!=m.width||h!=m.height)return false;
            }else if(sequence!=1)return false;
        }else if(sequence!=1||epoch<=s_->last_epoch||capture_ns<s_->last_capture)return false;
        s_->last_epoch=epoch;s_->last_capture=capture_ns;s_->latest=std::move(next);return true;
    }
};
class Subscriber {
    friend class Registry;
    std::shared_ptr<detail::State> s_;
    uint64_t epoch_=0,sequence_=0,revision_=0;
    explicit Subscriber(std::shared_ptr<detail::State> s):s_(std::move(s)){}
public:
    Subscriber(const Subscriber&)=delete;Subscriber& operator=(const Subscriber&)=delete;
    // Single owner/worker cursor. Skipped independent latents do not need an IDR.
    bool current(const Frame& frame)const{
        std::lock_guard l(s_->mutex);
        return !s_->closed&&s_->latest&&s_->stream==frame.meta.stream&&s_->latest->meta.epoch==frame.meta.epoch;
    }
    Read poll(uint64_t demand_ns=0){
        std::lock_guard l(s_->mutex);
        if(s_->closed)return {{},false,false,true};
        s_->demand=std::max(s_->demand,demand_ns);
        const bool invalidated=revision_!=s_->revision;
        revision_=s_->revision;
        auto f=s_->latest;
        if(!f){if(invalidated){epoch_=sequence_=0;return {{},true,false,false};}return {};}
        if(epoch_==f->meta.epoch&&sequence_==f->meta.sequence)return {};
        const bool reset=epoch_!=f->meta.epoch;
        const bool gap=!reset&&f->meta.sequence-sequence_>1;
        epoch_=f->meta.epoch;sequence_=f->meta.sequence;
        return {std::move(f),reset,gap,false};
    }
};
class Registry {
    std::mutex mutex_;
    std::map<std::string,std::weak_ptr<detail::State>,std::less<>> names_;
    uint64_t next_=0;
public:
    std::unique_ptr<Publisher> publish(std::string name,Identity id,std::vector<std::string> dependencies={}){
        if(!detail::name_ok(name)||!id.valid()||dependencies.size()>2||!std::all_of(dependencies.begin(),dependencies.end(),detail::name_ok))return {};
        std::lock_guard l(mutex_);
        for(auto it=names_.begin();it!=names_.end();){
            auto s=it->second.lock();bool closed=!s;
            if(s){std::lock_guard sl(s->mutex);closed=s->closed;}
            if(closed)it=names_.erase(it);else ++it;
        }
        if(names_.size()>=16||names_.count(name)||next_==UINT64_MAX)return {};
        // Reject cycles even when the referenced input was not yet registered.
        std::set<std::string> visited;
        auto reaches=[&](auto&& self,const std::string& n)->bool{
            if(n==name)return true;
            if(!visited.insert(n).second)return false;
            auto it=names_.find(n);
            if(it==names_.end())return false;
            auto state=it->second.lock();
            if(!state)return false;
            for(const auto& dep:state->dependencies)if(self(self,dep))return true;
            return false;
        };
        for(const auto& dep:dependencies)if(reaches(reaches,dep))return {};
        auto state=std::make_shared<detail::State>(id,++next_,std::move(dependencies));
        auto owner=std::unique_ptr<Publisher>(new Publisher(state));
        names_.emplace(std::move(name),state);return owner;
    }
    std::vector<std::string> names(){
        std::lock_guard l(mutex_);
        std::vector<std::string> result;
        for(const auto&[name,weak]:names_)if(auto state=weak.lock()){
            std::lock_guard sl(state->mutex);if(!state->closed)result.push_back(name);
        }
        return result;
    }
    // A terminal consumer refreshes the entire dependency graph,
    // including while an intermediate worker is blocked in inference.
    void request(std::string_view name,const Identity&id,uint64_t now){
        std::lock_guard l(mutex_);
        std::set<std::string> visited;
        auto touch=[&](auto&& self,std::string_view n)->void{
            if(!visited.emplace(n).second)return;
            auto it=names_.find(n);
            if(it==names_.end())return;
            auto s=it->second.lock();
            if(!s||s->id!=id)return;
            {std::lock_guard sl(s->mutex);if(s->closed)return;s->demand=std::max(s->demand,now);}
            for(const auto& dep:s->dependencies)self(self,dep);
        };
        touch(touch,name);
    }
    std::unique_ptr<Subscriber> subscribe(std::string_view name,const Identity&id){
        std::lock_guard l(mutex_);auto it=names_.find(name);
        if(it==names_.end())return {};
        auto s=it->second.lock();
        if(!s||s->id!=id)return {};
        std::lock_guard sl(s->mutex);
        if(s->closed)return {};
        return std::unique_ptr<Subscriber>(new Subscriber(s));
    }
};
}
