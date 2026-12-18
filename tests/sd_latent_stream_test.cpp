#include "core/sd_latent_stream.hpp"
#include <cassert>
#include <iostream>
#include <thread>
using namespace sight::sdlatent;
int main(){
    Registry bus;Identity id{};id.model.fill(1);id.vae.fill(2);
    auto wrong=id;wrong.vae[0]=3;
    assert(!bus.publish("",id));assert(!bus.publish("bad\n",id));assert(!bus.publish("bad",{}));
    auto p=bus.publish("A",id);assert(p&&!bus.publish("A",id));
    assert(!bus.subscribe("A",wrong));
    auto a=bus.subscribe("A",id),b=bus.subscribe("A",id);
    assert(a&&b&&!a->poll().frame);
    std::vector<float> z(256,2);
    assert(!p->push(1,2,8,8,1,z));
    assert(p->push(1,1,8,8,1,z));
    auto first=a->poll();assert(first.frame&&first.reset&&!first.skipped);
    assert(b->poll().frame==first.frame);
    assert(!a->poll().frame);
    assert(!p->push(1,1,8,8,2,z));
    assert(!p->push(1,2,16,8,2,std::vector<float>(512)));
    assert(!p->push(1,2,8,8,0,z));
    z[0]=65;assert(!p->push(1,2,8,8,2,z));z[0]=3;
    assert(p->push(1,2,8,8,2,z));assert(p->push(1,3,8,8,3,z));
    auto gap=b->poll();assert(gap.frame&&gap.skipped&&!gap.reset);
    assert(first.frame->values[0]==2&&gap.frame->values[0]==3);
    assert(p->push(2,1,16,8,4,std::vector<float>(512)));
    assert(a->poll().reset&&b->poll().reset);
    auto token=p->stream();p.reset();
    assert(a->poll().closed&&!bus.subscribe("A",id));
    auto replacement=bus.publish("A",id);assert(replacement&&replacement->stream()!=token);
    assert(a->poll().closed);
    auto c=bus.subscribe("A",id);
    assert(replacement->push(1,1,8,8,5,z)&&c->poll().reset);
    std::thread producer([&]{for(uint64_t i=2;i<=500;++i)assert(replacement->push(1,i,8,8,i+4,z));});
    producer.join();
    assert(c->poll().frame->meta.sequence==500);
    std::vector<std::unique_ptr<Publisher>> others;
    for(int i=0;i<15;++i){auto x=bus.publish(std::to_string(i),id);assert(x);others.push_back(std::move(x));}
    assert(!bus.publish("overflow",id));
    others.pop_back();assert(bus.publish("space",id));
    {
        Registry graph;
        auto stage=graph.publish("stage",id,{"feed"});
        assert(stage&&!graph.publish("feed",id,{"stage"}));
        assert(!graph.publish("self",id,{"self"}));
        auto feed=graph.publish("feed",id);
        assert(feed);
        assert(graph.names()==std::vector<std::string>({"feed","stage"}));
        auto sink=graph.subscribe("stage",id);
        assert(sink&&!stage->last_demand());
        assert(!sink->poll(100).frame&&stage->last_demand()==100);
        graph.request("stage",id,105);assert(stage->last_demand()==105&&feed->last_demand()==105);
        graph.request("stage",wrong,200);assert(stage->last_demand()==105&&feed->last_demand()==105);
        assert(stage->push(1,1,8,8,100,z,200,true));
        auto r=sink->poll(210);assert(r.frame&&r.frame->generated&&r.frame->ready_ns==200&&sink->current(*r.frame));
        assert(!stage->push(1,2,8,8,110,z,109,true));
        stage->invalidate();assert(!sink->current(*r.frame));
        auto cleared=sink->poll(220);assert(cleared.reset&&!cleared.frame&&!cleared.closed);
        assert(!sink->poll(230).reset);
        assert(!stage->push(1,1,8,8,300,z));
        assert(stage->push(2,1,8,8,300,z));
        assert(sink->poll(310).reset);
        assert(!graph.publish("third",id,{"stage","third"}));
    }
    std::cout<<"SD_LATENT_STREAM_UNIT_PASS=1\n";
}
