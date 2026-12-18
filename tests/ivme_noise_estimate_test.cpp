#include "core/ivme-noise-estimate.hpp"

#include <cstdlib>
#include <iostream>
#include <random>

int main()
{
    constexpr uint32_t w=384,h=256;
    std::vector<uint8_t> rgba(size_t(w)*h*4,255);
    auto fill=[&](auto sample){
        for(uint32_t j=0;j<h;++j)
            for(uint32_t i=0;i<w;++i){
                const auto p=(size_t(j)*w+i)*4;
                rgba[p+1]=static_cast<uint8_t>(sample(i,j));
                rgba[p+3]=255;
            }
    };
    auto expect=[](bool ok,const char* check){
        if(!ok){std::cerr<<check<<" failed\n";std::exit(1);}
    };
    auto all=[&]{return lll::estimate_ivme_sigma(rgba.data(),w,h,0,0,w,h);};
    std::mt19937 rng(0x13579);
    std::normal_distribution<double> normal(0.,1.);
    for(double target:{3.,12.,25.,45.}){
        fill([&](auto x,auto y){
            if(x<w/3)return ((x+y)%2==0)?250:20;
            return std::clamp(int(std::lround(128+target*normal(rng))),0,255);
        });
        auto actual=all();
        std::cout<<"target="<<target<<" estimate="<<actual.value_or(-1)<<"\n";
        expect(actual&&std::abs(*actual-target)<=std::max(1.,target*.17),"Gaussian flat patches among texture");
        expect(!lll::estimate_ivme_sigma(rgba.data(),w,h,0,0,w/3,h),"ROI cannot sample outside selected pixels");
    }
    fill([](auto x,auto){return x<191?80:160;});
    auto zero=all();
    expect(zero&&*zero==0.,"step edge is not noise");
    fill([](auto x,auto y){return ((x+y)%2==0)?180:70;});
    expect(!all(),"fine checkerboard is not noise");
    fill([](auto x,auto){return ((x/2)%2==0)?180:70;});
    expect(!all(),"fine strips are not noise");
    fill([](auto,auto){return 255;});
    expect(!all(),"clipped highlight is not a calibration target");
    fill([](auto,auto){return 128;});
    for(size_t k=3;k<rgba.size();k+=4)rgba[k]=128;
    expect(!all(),"transparent input rejected");
    expect(!lll::estimate_ivme_sigma(rgba.data(),w,h,w,0,32,32),"invalid ROI rejected");
    expect(!lll::estimate_ivme_sigma(rgba.data(),w,h,0,0,16,16),"small ROI rejected");
    std::cout<<"Ivme scalar noise calibration fixtures passed\n";
}
