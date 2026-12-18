#include "core/da3_client.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#define CHECK(x) do{if(!(x)){std::cerr<<"DA3 check "<<__LINE__<<": "<<#x<<" "<<client.last_error()<<"\n";return 1;}}while(0)
int main(int argc,char**argv){
    if(argc!=4)return 2;
    lll::Da3Client client;
    std::ifstream f(argv[3],std::ios::binary);
    std::vector<uint8_t> rgb((std::istreambuf_iterator<char>(f)),{});
    CHECK(rgb.size()==224*140*3);
    std::vector<uint8_t> mask{17};
    CHECK(!client.load("/nonexistent/sight-da3-worker",argv[2])&&!client.ready());
    CHECK(!client.load(argv[1],"/nonexistent/da3.gguf"));
    CHECK(!client.ready());
    CHECK(client.load(argv[1],argv[2]));
    CHECK(client.ready());
    CHECK(!client.estimate(rgb.data(),223,140,mask)&&mask==std::vector<uint8_t>{17});
    CHECK(client.estimate(rgb.data(),224,140,mask));
    CHECK(mask.size()==224*140);
    auto [mn,mx]=std::minmax_element(mask.begin(),mask.end());
    CHECK(*mn==0&&*mx==255);
    auto old=mask;
    CHECK(client.estimate(rgb.data(),224,140,mask)&&mask==old);
    auto mirrored=rgb;
    for(size_t y=0;y<140;++y)for(size_t x=0;x<224;++x)for(size_t c=0;c<3;++c)
        mirrored[(y*224+x)*3+c]=rgb[(y*224+223-x)*3+c];
    CHECK(client.estimate(mirrored.data(),224,140,mask)&&mask!=old);
    CHECK(client.estimate(rgb.data(),224,140,mask)&&mask==old);
    CHECK(!client.load(argv[1],"/nonexistent/da3.gguf")&&!client.ready());
    CHECK(!client.estimate(rgb.data(),224,140,mask)&&mask==old);
    CHECK(client.load(argv[1],argv[2]));
    CHECK(client.estimate(rgb.data(),224,140,mask)&&mask==old);
    CHECK(!client.estimate(rgb.data(),224,140,mask,[]{return true;})&&!client.ready()&&mask==old);
    CHECK(client.load(argv[1],argv[2]));
    CHECK(client.estimate(rgb.data(),224,140,mask)&&mask==old);
    std::cout<<"SIGHT_DA3_REAL_WORKER=1 dimensions=224x140 reload=1 stable=1 changed=1 invalid=1\n";
}
