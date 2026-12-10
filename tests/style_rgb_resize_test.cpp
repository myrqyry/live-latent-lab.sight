#include "core/style_rgb_resize.hpp"
#include <array>
#include <cmath>
#include <iostream>

int main()
{
    std::array<float,9> r{},g{},b{};
    const std::array<uint8_t,3> single{10,20,30};
    lll::resize_bilinear_rgb(single.data(),1,1,r.data(),g.data(),b.data(),3,3);
    for (size_t i=0;i<9;++i)
        if (r[i]!=10 || g[i]!=20 || b[i]!=30) return 1;
    const std::array<uint8_t,12> pixels{10,20,30, 30,40,50, 50,60,70, 90,100,110};
    lll::resize_bilinear_rgb(pixels.data(),2,2,r.data(),g.data(),b.data(),3,3);
    if (r[0]!=10 || r[2]!=30 || r[6]!=50 || r[8]!=90 || r[4]!=45 ||
        g[8]!=100 || b[8]!=110) return 2;
    std::cout << "PASS RGB bilinear resize preserves corners and single-pixel input\n";
}
