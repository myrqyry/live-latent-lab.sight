#pragma once
#include <obs.h>
#include <memory>
#include "renderloom_revision_v1.h"
namespace sight::interop {
using CaptureSource = std::shared_ptr<obs_weak_source_t>;
inline CaptureSource capture_source(obs_source_t *source) {
    auto *weak=source?obs_source_get_weak_source(source):nullptr;
    return weak?CaptureSource(weak,obs_weak_source_release):CaptureSource{};
}
inline bool matches_source(const CaptureSource &source,obs_source_t *expected) {
    return source&&expected&&!obs_weak_source_expired(source.get())&&
        obs_weak_source_references_source(source.get(),expected);
}
struct ContentRevision {
    uint64_t generation=0, revision=0;
    bool valid() const { return generation && revision; }
    bool operator==(const ContentRevision &o) const {
        return generation==o.generation && revision==o.revision;
    }
};
// Graphics-thread owned. A weak reference distinguishes object lifetimes
// without creating a parent/filter reference cycle.
class RevisionClient {
    obs_weak_source_t *owner_=nullptr;
    renderloom_revision_provider_v1 provider_{};
    bool settled_filter_=false;
public:
    RevisionClient()=default;
    RevisionClient(const RevisionClient&)=delete;
    RevisionClient& operator=(const RevisionClient&)=delete;
    ~RevisionClient() { reset(); }
    void reset() {
        if(owner_) obs_weak_source_release(owner_);
        owner_=nullptr; provider_={}; settled_filter_=false;
    }
    bool bind(obs_source_t *target, bool &changed, bool settled_filter=false) {
        changed=false;
        if(!target) {reset();return false;}
        auto *weak=obs_source_get_weak_source(target);
        if(weak==owner_ && settled_filter==settled_filter_) { if(weak) obs_weak_source_release(weak); return provider_.read; }
        changed=true; reset(); owner_=weak; settled_filter_=settled_filter;
        if(!weak) return false;
        provider_.size=sizeof(provider_); provider_.abi=RENDERLOOM_REVISION_ABI_V1;
        uint8_t storage[128]; calldata_t args;
        calldata_init_fixed(&args,storage,sizeof(storage));
        calldata_set_ptr(&args,"provider",&provider_);
        if(!proc_handler_call(obs_source_get_proc_handler(target),settled_filter ? RENDERLOOM_FILTER_REVISION_PROC_V1 : RENDERLOOM_REVISION_PROC_V1,&args) ||
           provider_.size!=sizeof(provider_) || provider_.abi!=RENDERLOOM_REVISION_ABI_V1)
            provider_={};
        return provider_.read;
    }
    // Resolve the retained weak identity before invoking a foreign callback.
    // A topology change or expired owner cannot reuse an old raw context.
    ContentRevision read_bound(obs_source_t *expected=nullptr,uint32_t width=0,uint32_t height=0) const {
        if(!provider_.read)return {};
        auto *held=obs_weak_source_get_source(owner_);
        if(!held)return {};
        ContentRevision r;
        if((!expected||held==expected)&&obs_source_enabled(held)&&!obs_source_removed(held)&&
           (!width||obs_source_get_base_width(held)==width)&&
           (!height||obs_source_get_base_height(held)==height)&&
           provider_.read(provider_.context,&r.generation,&r.revision)==1&&r.valid()){
            obs_source_release(held);return r;
        }
        obs_source_release(held);return {};
    }
    ContentRevision read() const {return read_bound();}
};

}
