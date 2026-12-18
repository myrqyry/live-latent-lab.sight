#include "core/mlvc_stream.hpp"
#include <cassert>
#include <iostream>
#include <latch>
#include <thread>
using namespace sight::mlvc;
using namespace mlvc_live;
static constexpr auto hash="c37ee2f5aa418c1fbdd44e4bd95483faad84cbea592367b305e787042f845457";
Packet packet(uint32_t seq,bool idr=false,uint32_t epoch=1){
    Packet p;
    p.info={encode_magic,epoch,seq,320,180,idr?0u:1u,seq-1,seq>1?seq-2:0,16,1,16};
    p.qp=22;p.bytes.resize(16,uint8_t(seq));return p;
}
int main(){
    StreamRegistry registry;
    assert(!registry.publish("",hash));
    assert(!registry.publish("camera","bad model"));
    auto producer=registry.publish("camera",hash,{3,48});
    assert(producer&&!registry.publish("camera",hash));
    assert((registry.names()==std::vector<std::string>{"camera"}));
    assert(!registry.subscribe("camera","bad model"));
    auto fast=registry.subscribe("camera",hash),slow=registry.subscribe("camera",hash);
    assert(fast&&slow&&producer->needs_keyframe());
    assert(!producer->push(packet(1),1));
    assert(producer->push(packet(1,true),1)&&!producer->needs_keyframe());
    auto a=fast->poll();
    assert(a.frame&&a.reset&&a.frame->timestamp_ns==1&&a.frame->packet.bytes[0]==1);
    assert(!fast->poll().frame);
    assert(!producer->push(packet(3),3));
    assert(!producer->push(packet(2),0));
    for(unsigned i=2;i<=5;++i){
        assert(producer->push(packet(i),i));
        auto n=fast->poll();
        assert(n.frame&&!n.reset&&n.frame->packet.info.sequence==i);
    }
    assert(producer->buffered_packets()==3&&producer->buffered_bytes()==48);
    assert(!slow->poll().frame&&producer->needs_keyframe());
    assert(producer->push(packet(6,true),6)&&!producer->needs_keyframe());
    auto b=slow->poll(),c=fast->poll();
    assert(b.frame&&b.reset&&b.frame==c.frame&&!c.reset);
    assert(a.frame->packet.bytes[0]==1); // borrowed immutable frame survives eviction
    auto late=registry.subscribe("camera",hash);
    assert(late&&late->poll().reset);
    assert(!producer->push(packet(1,false,2),7));
    assert(producer->push(packet(1,true,2),7));
    auto e=fast->poll();
    assert(e.frame&&e.reset&&e.frame->packet.info.epoch==2);
    producer.reset();
    assert(fast->poll().closed&&registry.names().empty());
    auto replacement=registry.publish("camera",hash);
    assert(replacement&&registry.subscribe("camera",hash));
    auto mismatch=std::string(hash);mismatch[0]='a';
    assert(!registry.subscribe("camera",mismatch));
    assert(!registry.publish("too big",hash,{121,48}));
    auto byte_limited=registry.publish("bounded",hash,{120,32});
    assert(byte_limited&&byte_limited->push(packet(1,true),1));
    auto reader=registry.subscribe("bounded",hash);
    assert(reader->poll().frame);
    assert(byte_limited->push(packet(2),2)&&byte_limited->push(packet(3),3));
    assert(byte_limited->buffered_bytes()==32&&byte_limited->buffered_packets()==2);
    reader->resync();assert(!reader->poll().frame&&byte_limited->needs_keyframe());
    assert(byte_limited->push(packet(4,true),4));
    assert(reader->poll().reset);
    std::vector<std::unique_ptr<StreamPublisher>> owners;
    for(int i=0;i<14;++i){
        auto next=registry.publish("test"+std::to_string(i),hash);
        assert(next);owners.push_back(std::move(next));
    }
    assert(!registry.publish("overflow",hash));
    owners.pop_back();assert(registry.publish("overflow",hash));
    // Consumer owns one old packet while the producer runs on another
    // thread. There is no decoder-held lock or per-reader backlog.
    StreamRegistry concurrent;
    auto writer=concurrent.publish("concurrent",hash,{4,64});
    auto held=concurrent.subscribe("concurrent",hash);
    assert(writer->push(packet(1,true),1));
    std::latch borrowed(1),written(1);
    std::thread reader_thread([&]{
        auto old=held->poll();assert(old.frame&&old.reset);
        borrowed.count_down();written.wait();
        assert(old.frame->packet.bytes[0]==1);
        assert(!held->poll().frame&&writer->needs_keyframe());
    });
    borrowed.wait();
    for(uint32_t i=2;i<=1000;++i)assert(writer->push(packet(i),i));
    assert(writer->buffered_packets()==4&&writer->buffered_bytes()==64);
    written.count_down();reader_thread.join();
    assert(writer->push(packet(1001,true),1001));
    auto resumed=held->poll();assert(resumed.reset&&resumed.frame->packet.info.sequence==1001);
    std::cout<<"MLVC_STREAM_UNIT_PASS=1\n";
}
