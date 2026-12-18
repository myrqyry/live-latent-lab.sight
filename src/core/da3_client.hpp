#pragma once
#include "da3_protocol.hpp"
#include "neural_render_process.hpp"
#include <cstring>
#include <filesystem>
#include <functional>
namespace lll {
// A persistent worker owns all ggml/CUDA state. The caller owns the client
// on its existing inference thread. No frame files or shell invocations.
class Da3Client {
    sight::nr::Process process_;
    bool ready_=false;
    std::string error_;
    std::vector<uint8_t> request_,response_;
    bool fail(const char* why){error_=why;close();return false;}
public:
    using Cancel=std::function<bool()>;
    void close(){ready_=false;process_.close();}
    bool ready() const{return ready_;}
    const std::string& last_error() const{return error_;}
    bool load(const std::string& worker,const std::string& model,const Cancel& cancel={}){
        close();error_.clear();
        std::error_code ec;
        if(!std::filesystem::is_regular_file(model,ec))return fail("DA3 model not found");
        if(!std::filesystem::is_regular_file(worker,ec))return fail("Optional native DA3 worker unavailable");
        if(!process_.start({worker,model}))return fail("Could not start DA3 worker");
        const da3::Header hello{da3::magic,da3::version,0,0};
        request_.resize(sizeof(hello));std::memcpy(request_.data(),hello.data(),sizeof(hello));
        if(!process_.exchange(request_,response_,15000,[&]{return cancel&&cancel();},sizeof(hello)))
            return fail("DA3 worker failed or timed out loading CUDA model");
        da3::Header reply{};std::memcpy(reply.data(),response_.data(),sizeof(reply));
        if(reply!=hello)return fail("DA3 worker rejected model or CUDA unavailable");
        ready_=true;return true;
    }
    bool estimate(const uint8_t* rgb,uint32_t w,uint32_t h,std::vector<uint8_t>& mask,const Cancel& cancel={}){
        if(!ready_||!rgb||!da3::dimensions(w,h))return false;
        const da3::Header hdr{da3::magic,da3::version,w,h};
        const auto n=da3::pixels(w,h);
        request_.resize(sizeof(hdr)+n*3);
        std::memcpy(request_.data(),hdr.data(),sizeof(hdr));
        std::memcpy(request_.data()+sizeof(hdr),rgb,n*3);
        if(!process_.exchange_framed(request_,response_,3000,[&]{return cancel&&cancel();},sizeof(hdr),
           [&](const auto& data)->std::optional<size_t>{
               da3::Header reply{};std::memcpy(reply.data(),data.data(),sizeof(reply));
               if(reply!=hdr)return std::nullopt;
               return n;
           }))return fail("DA3 inference failed, cancelled or timed out");
        mask.assign(response_.begin()+sizeof(hdr),response_.end());return true;
    }
};
}
