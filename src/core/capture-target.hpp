#pragma once
#include <obs.h>

namespace sight {
// One producer-owned weak identity. The graphics thread changes the binding
// under the output mutex; readers hold that same mutex. No strong reference
// is retained to a removed source. Never compare only dimensions or names.
class CaptureTarget {
    obs_weak_source_t* weak_=nullptr;
public:
    CaptureTarget()=default;
    CaptureTarget(const CaptureTarget&)=delete;
    CaptureTarget& operator=(const CaptureTarget&)=delete;
    ~CaptureTarget(){if(weak_)obs_weak_source_release(weak_);}
    bool bound()const{return weak_!=nullptr;}
    bool matches(obs_source_t* source)const{
        return source&&weak_&&!obs_weak_source_expired(weak_)&&
            obs_weak_source_references_source(weak_,source);
    }
    bool bind(obs_source_t* source){
        auto* next=source?obs_source_get_weak_source(source):nullptr;
        if(!next)return false;
        if(weak_)obs_weak_source_release(weak_);
        weak_=next;return true;
    }
};
}
