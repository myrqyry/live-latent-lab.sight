#pragma once
#include "tools/live-worker/protocol.hpp"
#include <array>
#include <cstddef>
#include <algorithm>
#include <vector>
namespace sight::mlvc {
struct Command {uint32_t flags=0,slot=0;bool cycle=false;};
// Mirror the native worker's slot lifetime using confirmed replies only.
// No stale slot is ever sent to the worker.
struct Temporal {
    std::array<int64_t,4> slots{-1,-1,-1,-1};
    uint32_t last_idr=0,cycle_slot=1,cycle_mark_seq=0;
    int64_t cycle_anchor=-1;
    void reset_cycle(){cycle_slot=1;cycle_mark_seq=0;cycle_anchor=-1;}
    Command choose(uint32_t seq,uint32_t interval,uint32_t slot,uint32_t key_interval,
                   uint32_t manual,uint32_t manual_slot,uint32_t cycle_interval=0)const{
        using namespace mlvc_live;
        if(seq==1)return {};
        if(manual==IDR)return {IDR,0};
        if(manual==MARK&&manual_slot<slots.size())return {MARK,manual_slot};
        if(manual==RECOVER){
            if(manual_slot<slots.size()&&slots[manual_slot]>=0)return {RECOVER,manual_slot};
            return {};
        }
        if(key_interval&&seq-last_idr>=key_interval)return {IDR,0};
        // Establish one anchor, recover it after the configured number of
        // processed frames, then rotate to the next slot. Never target a
        // newer slot that a recovery may have invalidated.
        if(cycle_interval){
            if(cycle_anchor<0||slots[cycle_slot]!=cycle_anchor)return {MARK,cycle_slot,true};
            if(seq-cycle_mark_seq>=cycle_interval)return {RECOVER,cycle_slot,true};
            return {};
        }
        // Preserve legacy sequence-based repeat interval (first recover
        // at sequence N, then every N processed frames).
        if(interval>=2&&seq%interval==0&&slot<slots.size()&&slots[slot]>=0)return {RECOVER,slot};
        return {};
    }
    void observe(uint32_t seq,Command c,const mlvc_live::Reply& reply,uint32_t cycle_interval=0){
        using namespace mlvc_live;
        if(reply.frame_type==0){slots.fill(-1);slots[0]=reply.frame_index;last_idr=seq;reset_cycle();}
        else {
            if(reply.frame_type==2)for(auto& s:slots)if(s>reply.reference_index)s=-1;
            if(c.flags==MARK&&c.slot<slots.size())slots[c.slot]=reply.frame_index;
            if(!cycle_interval||(!c.cycle&&c.flags))reset_cycle();
            else if(c.cycle&&c.flags==MARK){cycle_anchor=reply.frame_index;cycle_mark_seq=seq;}
            else if(c.cycle&&c.flags==RECOVER&&reply.frame_type==2){
                cycle_slot=cycle_slot%3+1;cycle_anchor=-1;cycle_mark_seq=0;
            }
        }
    }
};
inline void blend_feedback(std::vector<uint8_t>& frame,const std::vector<uint8_t>& previous,unsigned percent){
    if(!percent||frame.size()!=previous.size())return;
    percent=std::min(percent,100u);
    for(std::size_t i=0;i<frame.size();++i)
        frame[i]=uint8_t((unsigned(frame[i])*(100-percent)+unsigned(previous[i])*percent+50)/100);
}
// Spatial selection works in 2x2 luma cells and their shared UV pair.
struct Spatial {
    uint32_t mode=0,coverage=50,position=0,period=0,cell=8;
};
inline std::size_t blend_spatial(std::vector<uint8_t>& frame,const std::vector<uint8_t>& previous,
                                uint32_t w,uint32_t h,unsigned percent,Spatial settings,uint32_t sequence){
    if(!percent||!w||!h||(w&1)||(h&1)||w>4096||h>2160)return 0;
    const std::size_t pixels=std::size_t(w)*h;
    if(frame.size()!=pixels*3/2||previous.size()!=frame.size())return 0;
    if(settings.mode==0){blend_feedback(frame,previous,percent);return pixels/4;}
    if(settings.mode>3)return 0;
    const uint32_t cols=w/2,rows=h/2,axis=settings.mode==2?rows:cols;
    const uint32_t coverage=std::min(settings.coverage,100u);
    if(settings.mode!=3&&!coverage)return 0;
    const uint32_t span=(axis*coverage+99)/100;
    uint32_t shift=0;
    if(settings.period&&sequence)shift=uint32_t(uint64_t((sequence-1)%settings.period)*axis/settings.period);
    const uint32_t start=(axis*std::min(settings.position,100u)/100+shift)%axis;
    const uint32_t cell=std::max(1u,settings.cell);
    percent=std::min(percent,100u);
    std::size_t count=0;
    auto blend=[&](std::size_t i){frame[i]=uint8_t((unsigned(frame[i])*(100-percent)+unsigned(previous[i])*percent+50)/100);};
    for(uint32_t y=0;y<rows;++y){
        for(uint32_t x=0;x<cols;++x){
            const auto coord=settings.mode==2?y:x;
            const bool selected=settings.mode==3?(((x+start)%cols/cell+y/cell)%2==0):
                ((coord+axis-start)%axis<span);
            if(!selected)continue;
            const auto i=std::size_t(2*y)*w+2*x;
            blend(i);blend(i+1);blend(i+w);blend(i+w+1);
            const auto uv=pixels+std::size_t(y)*w+2*x;
            blend(uv);blend(uv+1);++count;
        }
    }
    return count;
}
}
