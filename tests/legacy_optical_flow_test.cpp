#include "core/optical_flow.hpp"
#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    lll::OpticalFlow flow;
    // Normal partial-edge blocks and a source resolution change.
    for (const auto [w,h] : {std::pair{13,11}, std::pair{21,17}, std::pair{1,1}}) {
        std::vector<uint8_t> frame(size_t(w)*h);
        for (size_t i=0;i<frame.size();++i)
            frame[i]=static_cast<uint8_t>((i*37+17)%251);
        if (!flow.compute(frame.data(),frame.data(),w,h))
            return 1;
        const auto& field=flow.get_flow();
        if (field.width!=w || field.height!=h ||
            field.dx.size()!=frame.size() || field.dy.size()!=frame.size())
            return 2;
        for (size_t i=0;i<frame.size();++i)
            if (!std::isfinite(field.dx[i]) || !std::isfinite(field.dy[i]) ||
                std::abs(field.dx[i])>0.0001f || std::abs(field.dy[i])>0.0001f)
                return 3;
    }
    // Known fractional translation; sample interior block anchors to avoid
    // interpolated edge vectors and verify the opt-in path improves error.
    constexpr int w=64,h=48;
    std::vector<uint8_t> prev(w*h), curr(w*h);
    auto sample=[](double x,double y) {
        return static_cast<uint8_t>(std::lround(128+42*std::sin(x*.54)+36*std::cos(y*.61)
            +24*std::sin(x*.22+y*.37)));
    };
    for(int y=0;y<h;++y)
        for(int x=0;x<w;++x){
            prev[y*w+x]=sample(x,y);
            curr[y*w+x]=sample(x-1.35,y+0.35);
        }
    lll::OpticalFlowConfig cfg;
    cfg.block_size=8;cfg.search_range=3;cfg.smoothing=0;
    flow.configure(cfg);
    if(!flow.compute(prev.data(),curr.data(),w,h)) return 4;
    auto error=[&](){
        double sum=0;
        for(int y=8;y<=32;y+=8)
            for(int x=8;x<=48;x+=8){
                const auto &f=flow.get_flow();
                sum+=std::hypot(f.dx[y*w+x]-1.35,f.dy[y*w+x]+.35);
            }
        return sum/24;
    };
    const auto integer_error=error();
    cfg.subpixel=true;
    flow.configure(cfg);
    if(!flow.compute(prev.data(),curr.data(),w,h)) return 5;
    const auto refined_error=error();
    std::cout<<"fractional motion error: "<<integer_error<<" -> "<<refined_error<<"\n";
    if(!(refined_error<integer_error*.8)) return 6;
    if(!flow.compute(prev.data(),prev.data(),w,h)) return 7;
    if(flow.get_average_motion()>1e-5f) return 8;
    lll::KeyframeManager manager;
    if(!manager.is_keyframe(0,0,0) || manager.is_keyframe(1,0,0) ||
       !manager.is_keyframe(2,30,0) || manager.is_keyframe(3,0,0) ||
       !manager.is_keyframe(7,0,0) || !manager.is_keyframe(8,0,51)) return 9;
    lll::KeyframeManager::Config key_cfg;
    key_cfg.motion_threshold=2.0f;
    manager.configure(key_cfg);
    if(manager.is_keyframe(9,2,0) || !manager.is_keyframe(10,2.01f,0)) return 10;
    key_cfg.motion_threshold=0;
    manager.configure(key_cfg);
    if(manager.is_keyframe(11,100,0) || !manager.is_keyframe(15,0,0)) return 11;
    std::cout << "PASS optical flow partial blocks, fractional motion and keyframe policy\n";
}
