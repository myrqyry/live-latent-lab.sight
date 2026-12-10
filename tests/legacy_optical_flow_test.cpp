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
    std::cout << "PASS optical flow partial blocks and geometry changes\n";
}
