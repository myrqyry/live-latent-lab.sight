#pragma once
// In-process, worker-thread-only packet fanout. Not a public plugin ABI.
#include "core/mlvc_client.hpp"
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
namespace sight::mlvc {
struct StreamLimits {
    size_t packets=120,bytes=8*1024*1024;
};
struct StreamFrame {
    Packet packet;
    uint64_t timestamp_ns;
};
struct StreamRead {
    std::shared_ptr<const StreamFrame> frame;
    bool reset=false,closed=false;
};
namespace stream_detail {
struct State {
    explicit State(std::string id,StreamLimits l):model(std::move(id)),limits(l){}
    const std::string model;
    const StreamLimits limits;
    std::mutex mutex;
    std::deque<std::shared_ptr<const StreamFrame>> frames;
    size_t bytes=0;
    uint32_t epoch=0,sequence=0,width=0,height=0;
    uint64_t timestamp=0;
    bool closed=false,keyframe=true;
};
inline bool model_valid(std::string_view id){
    return id.size()==64&&std::all_of(id.begin(),id.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');});
}
inline bool name_valid(std::string_view name){
    return !name.empty()&&name.size()<=96&&std::all_of(name.begin(),name.end(),[](unsigned char c){return c>=32&&c!=127;});
}
}
class StreamPublisher {
    friend class StreamRegistry;
    std::shared_ptr<stream_detail::State> s_;
    explicit StreamPublisher(std::shared_ptr<stream_detail::State> s):s_(std::move(s)){}
public:
    StreamPublisher(const StreamPublisher&)=delete;
    StreamPublisher& operator=(const StreamPublisher&)=delete;
    ~StreamPublisher(){
        std::lock_guard lock(s_->mutex);
        s_->closed=true;s_->frames.clear();s_->bytes=0;
    }
    bool needs_keyframe()const{std::lock_guard lock(s_->mutex);return s_->keyframe;}
    size_t buffered_packets()const{std::lock_guard lock(s_->mutex);return s_->frames.size();}
    size_t buffered_bytes()const{std::lock_guard lock(s_->mutex);return s_->bytes;}
    // Ownership transfers only to immutable shared storage. No consumer
    // callbacks, waits for decoding, or per-consumer packet queues.
    bool push(Packet p,uint64_t timestamp_ns){
        const auto& r=p.info;
        if(r.magic!=mlvc_live::encode_magic||!r.epoch||!r.sequence||r.frame_type>2||
           !mlvc_live::size_allowed(r.width,r.height)||p.qp>51||p.bytes.empty()||
           p.bytes.size()>mlvc_live::max_packet_bytes||p.bytes.size()>s_->limits.bytes||
           p.bytes.size()!=r.encoded_bytes||p.bytes.size()!=r.payload)return false;
        auto frame=std::make_shared<const StreamFrame>(StreamFrame{std::move(p),timestamp_ns});
        const auto& info=frame->packet.info;
        std::lock_guard lock(s_->mutex);
        if(s_->closed||info.epoch<s_->epoch||(s_->epoch&&timestamp_ns<s_->timestamp))return false;
        const bool restart=info.epoch>s_->epoch;
        if(restart){
            if(info.sequence!=1||info.frame_type!=0)return false;
        }else if(s_->sequence==UINT32_MAX||info.sequence!=s_->sequence+1||
                 info.width!=s_->width||info.height!=s_->height)return false;
        // Append before mutating the old state (allocation can throw).
        s_->frames.push_back(frame);
        s_->bytes+=frame->packet.bytes.size();
        if(restart){
            while(s_->frames.size()>1){s_->bytes-=s_->frames.front()->packet.bytes.size();s_->frames.pop_front();}
        }
        s_->epoch=info.epoch;s_->sequence=info.sequence;s_->width=info.width;s_->height=info.height;
        s_->timestamp=timestamp_ns;
        if(info.frame_type==0)s_->keyframe=false;
        while(s_->frames.size()>s_->limits.packets||s_->bytes>s_->limits.bytes){
            s_->bytes-=s_->frames.front()->packet.bytes.size();s_->frames.pop_front();
        }
        return true;
    }
};
class StreamSubscriber {
    friend class StreamRegistry;
    std::shared_ptr<stream_detail::State> s_;
    uint32_t epoch_=0,sequence_=0;
    explicit StreamSubscriber(std::shared_ptr<stream_detail::State> s):s_(std::move(s)){}
public:
    // Cursor belongs to one consumer worker. Call after successfully consuming
    // the preceding packet; resync explicitly after decoder failure.
    StreamSubscriber(const StreamSubscriber&)=delete;
    StreamSubscriber& operator=(const StreamSubscriber&)=delete;
    void resync(){std::lock_guard lock(s_->mutex);epoch_=s_->epoch;sequence_=s_->sequence;s_->keyframe=true;waiting_=true;}
    StreamRead poll(){
        std::lock_guard lock(s_->mutex);
        if(s_->closed)return {{},false,true};
        if(s_->frames.empty()){s_->keyframe=true;return {};}
        const auto& first=s_->frames.front()->packet.info;
        const auto& last=s_->frames.back()->packet.info;
        const bool same=epoch_==last.epoch;
        const bool gap=!same||waiting_||!sequence_||uint64_t(sequence_)+1<first.sequence;
        if(!gap){
            if(sequence_>=last.sequence)return {};
            auto frame=s_->frames[size_t(sequence_+1-first.sequence)];
            sequence_=frame->packet.info.sequence;
            return {std::move(frame),false,false};
        }
        // Join at newest retained IDR, but never rewind a cursor within
        // its current epoch (especially after a failed decode).
        for(auto it=s_->frames.rbegin();it!=s_->frames.rend();++it){
            const auto& i=(*it)->packet.info;
            if(i.frame_type==0&&(!same||i.sequence>sequence_)){
                epoch_=i.epoch;sequence_=i.sequence;waiting_=false;
                return {*it,true,false};
            }
        }
        s_->keyframe=true;waiting_=true;return {};
    }
private:
    bool waiting_=false;
};
class StreamRegistry {
    std::mutex mutex_;
    std::map<std::string,std::weak_ptr<stream_detail::State>,std::less<>> streams_;
public:
    std::unique_ptr<StreamPublisher> publish(std::string name,std::string model,StreamLimits limits={}){
        if(!stream_detail::name_valid(name)||!stream_detail::model_valid(model)||
           !limits.packets||limits.packets>120||!limits.bytes||limits.bytes>8*1024*1024)return {};
        std::lock_guard lock(mutex_);
        for(auto it=streams_.begin();it!=streams_.end();){
            auto s=it->second.lock();
            bool closed=!s;
            if(s){std::lock_guard sl(s->mutex);closed=s->closed;}
            if(closed)it=streams_.erase(it);else ++it;
        }
        if(streams_.contains(name)||streams_.size()>=16)return {};
        auto s=std::make_shared<stream_detail::State>(std::move(model),limits);
        auto owner=std::unique_ptr<StreamPublisher>(new StreamPublisher(s));
        streams_.emplace(std::move(name),s);
        return owner;
    }
    // UI/settings thread discovery; never called by render/audio callbacks.
    std::vector<std::string> names(){
        std::lock_guard lock(mutex_);
        std::vector<std::string> result;
        for(auto& [name,weak]:streams_)if(auto s=weak.lock()){
            std::lock_guard sl(s->mutex);if(!s->closed)result.push_back(name);
        }
        return result;
    }
    std::unique_ptr<StreamSubscriber> subscribe(std::string_view name,std::string_view model){
        std::lock_guard lock(mutex_);
        auto it=streams_.find(name);
        if(it==streams_.end())return {};
        auto s=it->second.lock();
        if(!s||s->model!=model)return {};
        std::lock_guard sl(s->mutex);
        if(s->closed)return {};
        return std::unique_ptr<StreamSubscriber>(new StreamSubscriber(std::move(s)));
    }
};
}
