#include "core/cuda-warp-client.hpp"
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do{if(!(x)){std::fprintf(stderr,"FAIL %s\n",#x);return 1;}}while(false)
int main(int argc,char**argv){
    constexpr unsigned w=1280,h=768,fw=80,fh=48,bw=320,bh=192;
    const size_t n=size_t(w)*h;
    const std::vector<uint8_t> fresh(n,100),prev(n,120),rgb(n*3,80);
    const std::vector<float> flow(2*fw*fh,.25f);
    auto expected=fresh,actual=fresh;
    sight::MatteWarpScratch scratch;
    const auto changed=sight::warp_matte(expected,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,scratch);
    CHECK(changed>0);
    sight::CudaWarpClient client;
    size_t count=999;
    client.configure("/nonexistent/sight-warp-library.so");
    CHECK(!client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
    CHECK(actual==fresh&&count==999&&client.disabled());
    client.release();
    CHECK(client.disabled()); // history discontinuity is not permission to retry a broken backend
    client.configure("");
    CHECK(!client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
    CHECK(actual==fresh&&count==999);
    if(argc==2){
        client.configure(argv[1]);
        // A reserve larger than any local GPU must deny new allocation without
        // poisoning the backend or altering the caller's published output.
        CHECK(setenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB","1048576",1)==0);
        CHECK(!client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
        CHECK(actual==fresh&&count==999&&!client.disabled());
        CHECK(unsetenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB")==0);
        // Start small, then exercise pressure on growth as well as reuse.
        constexpr unsigned sw=64,sh=32,sfw=8,sfh=4;
        const std::vector<uint8_t> sf(sw*sh,100),sp(sw*sh,120),sr(sw*sh*3,80);
        const std::vector<float> sl(2*sfw*sfh,.25f);
        auto sa=sf,se=sf;
        const auto sc=sight::warp_matte(se,sr,sp,sr,sw,sh,sl,sfw,sfh,bw,bh,.6f,scratch);
        size_t small_count=0;
        CHECK(client.try_apply(sa,sr,sp,sr,sw,sh,sl,sfw,sfh,bw,bh,.6f,small_count));
        CHECK(sa==se&&small_count==sc);
        CHECK(setenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB","1048576",1)==0);
        CHECK(!client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
        CHECK(actual==fresh&&count==999&&!client.disabled());
        sa=sf;small_count=0;
        CHECK(client.try_apply(sa,sr,sp,sr,sw,sh,sl,sfw,sfh,bw,bh,.6f,small_count));
        CHECK(sa==se&&small_count==sc);
        CHECK(unsetenv("SIGHT_LONGPIPE_CUDA_WARP_RESERVE_MIB")==0);
        CHECK(client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
        CHECK(actual==expected&&count==changed&&!client.disabled());
        client.release();
        actual=fresh;
        CHECK(client.try_apply(actual,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,count));
        CHECK(actual==expected&&count==changed);
        // Explicit invalid geometry must leave published output untouched.
        actual=fresh;count=999;
        CHECK(!client.try_apply(actual,rgb,prev,rgb,w,h-1,flow,fw,fh,bw,bh,.6f,count));
        CHECK(actual==fresh&&count==999&&!client.disabled());
        // Existing client owns one slot; another independent worker may
        // retain its buffers, but a third must fall back without mutation.
        sight::CudaWarpClient second,third;
        second.configure(argv[1]);third.configure(argv[1]);
        auto b=fresh,c=fresh;
        size_t bc=0,cc=999;
        CHECK(second.try_apply(b,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,bc));
        CHECK(b==expected&&bc==changed);
        CHECK(!third.try_apply(c,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,cc));
        CHECK(c==fresh&&cc==999&&!third.disabled());
        second.release();
        CHECK(third.try_apply(c,rgb,prev,rgb,w,h,flow,fw,fh,bw,bh,.6f,cc));
        CHECK(c==expected&&cc==changed);
        std::puts("CUDA_WARP_SLOT_CAP_PASS");
    }
    std::puts("CUDA_WARP_CLIENT_PASS");
}
