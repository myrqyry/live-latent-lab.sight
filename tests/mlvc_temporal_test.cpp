#include "core/mlvc_temporal.hpp"
#include <cassert>
#include <iostream>
using namespace sight::mlvc;
using namespace mlvc_live;
int main(){
    Temporal t;
    assert(t.choose(1,3,0,0,MARK,1).flags==0);
    t.observe(1,{},Reply{.frame_type=0,.frame_index=0});
    assert(t.slots[0]==0 && t.slots[1]==-1);
    auto mark=t.choose(2,3,0,0,MARK,1);
    assert(mark.flags==MARK&&mark.slot==1);
    t.observe(2,mark,Reply{.frame_type=1,.frame_index=1});
    auto mark2=t.choose(3,3,0,0,MARK,2);
    t.observe(3,mark2,Reply{.frame_type=1,.frame_index=2});
    auto recover=t.choose(4,2,1,0,0,0);
    assert(recover.flags==RECOVER&&recover.slot==1);
    t.observe(4,recover,Reply{.frame_type=2,.frame_index=3,.reference_index=1});
    assert(t.slots[1]==1&&t.slots[2]==-1);
    assert(t.choose(5,0,2,0,RECOVER,2).flags==0);
    assert(t.choose(5,0,0,4,0,0).flags==IDR);
    t.observe(5,{IDR,0},Reply{.frame_type=0,.frame_index=0});
    assert(t.slots[0]==0&&t.slots[1]==-1);
    assert(t.choose(6,0,0,4,0,0).flags==0);
    assert(t.choose(9,0,0,4,0,0).flags==IDR);
    Temporal cycle;
    cycle.observe(1,{},Reply{.frame_type=0,.frame_index=0},3);
    for(uint32_t i=0;i<4;++i){
        uint32_t seq=2+i*4,slot=1+i%3;
        auto mark=cycle.choose(seq,2,0,0,0,0,3);
        assert(mark.flags==MARK&&mark.slot==slot&&mark.cycle);
        cycle.observe(seq,mark,Reply{.frame_type=1,.frame_index=seq-1},3);
        assert(cycle.choose(seq+1,2,0,0,0,0,3).flags==0);
        assert(cycle.choose(seq+2,2,0,0,0,0,3).flags==0);
        auto recover=cycle.choose(seq+3,2,0,0,0,0,3);
        assert(recover.flags==RECOVER&&recover.slot==slot&&recover.cycle);
        cycle.observe(seq+3,recover,Reply{.frame_type=2,.frame_index=seq+2,.reference_index=seq-1},3);
    }
    assert(cycle.choose(18,0,0,0,IDR,0,3).flags==IDR);
    cycle.observe(18,{IDR,0},Reply{.frame_type=0,.frame_index=0},3);
    assert(cycle.choose(19,0,0,0,0,0,3).slot==1);
    cycle.observe(19,{},Reply{.frame_type=1,.frame_index=1},0);
    assert(cycle.choose(20,0,0,0,0,0,0).flags==0);
    std::vector<uint8_t> a{0,100,255},b{200,200,0};
    blend_feedback(a,b,25);
    assert((a==std::vector<uint8_t>{50,125,191}));
    blend_feedback(a,b,100);
    assert(a==b);
    blend_feedback(a,{1},50);
    assert(a==b);
    // NV12 masks select complete 2x2 chroma cells.
    std::vector<uint8_t> nv(8*4*3/2,20),old(nv.size(),200);
    Spatial spatial{.mode=1,.coverage=50,.position=0};
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==4);
    for(unsigned y=0;y<4;y++)for(unsigned x=0;x<8;x++)
        assert(nv[y*8+x]==(x<4?200:20));
    for(unsigned y=0;y<2;y++)for(unsigned x=0;x<8;x++)
        assert(nv[32+y*8+x]==(x<4?200:20));
    nv.assign(nv.size(),20);spatial.position=75;
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==4);
    for(unsigned x=0;x<8;x++)assert(nv[x]==(x<2||x>=6?200:20));
    nv.assign(nv.size(),20);spatial.position=0;spatial.period=4;
    assert(blend_spatial(nv,old,8,4,50,spatial,3)==4);
    for(unsigned x=0;x<8;x++)assert(nv[x]==(x>=4?110:20));
    nv.assign(nv.size(),20);spatial={.mode=2,.coverage=50};
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==4);
    for(unsigned y=0;y<4;y++)assert(nv[y*8]==(y<2?200:20));
    nv.assign(nv.size(),20);spatial={.mode=3,.coverage=50,.cell=1};
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==4);
    for(unsigned y=0;y<4;y++)for(unsigned x=0;x<8;x++)
        assert(nv[y*8+x]==(((x/2+y/2)%2==0)?200:20));
    nv.assign(nv.size(),20);spatial={.mode=1,.coverage=0};
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==0&&nv[0]==20);
    assert(blend_spatial(nv,old,7,4,100,spatial,1)==0);
    spatial={.mode=1,.coverage=100};
    assert(blend_spatial(nv,old,8,4,100,spatial,1)==8&&nv==old);
    std::cout<<"MLVC_TEMPORAL_UNIT_PASS=1\n";
}
