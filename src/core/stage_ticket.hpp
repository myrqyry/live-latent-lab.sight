#pragma once
#include <chrono>
#include <cstdint>

namespace sight {
enum class StageAction { Empty, Wait, Read, Discard };
struct StageTicket {
    using Clock=std::chrono::steady_clock;
    bool pending=false;
    uint64_t video_frame=0,generation=0;
    uint32_t source_width=0,source_height=0,width=0,height=0;
    Clock::time_point captured{};
    void begin(uint64_t frame,uint64_t gen,uint32_t sw,uint32_t sh,
               uint32_t w,uint32_t h,Clock::time_point now) {
        video_frame=frame;generation=gen;source_width=sw;source_height=sh;
        width=w;height=h;captured=now;pending=true;
    }
    StageAction action(uint64_t frame,uint64_t gen,uint32_t sw,uint32_t sh,
                       Clock::time_point now) const {
        if(!pending)return StageAction::Empty;
        if(gen!=generation||sw!=source_width||sh!=source_height||
           frame<video_frame||now-captured>std::chrono::seconds(2))
            return StageAction::Discard;
        return frame==video_frame?StageAction::Wait:StageAction::Read;
    }
    void clear(){pending=false;}
};

}
