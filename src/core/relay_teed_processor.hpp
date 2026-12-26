#pragma once
#include "../interop/synapse_relay_client.hpp"
#include <memory>
#include <functional>
namespace lll {
// Remote backend uses the same RGB -> GRAY contract as the local TEED processor.
// Caller owns one instance on the preprocessor worker; never touch the render lane.
class RelayTeedProcessor {
    using Clock=std::chrono::steady_clock;
    std::unique_ptr<synapse_relay::Client> client_;
    synapse_relay::Digest model_{};
    std::string error_;
    Clock::time_point retry_{};
public:
    bool ready()const{return bool(client_);}
    const std::string& last_error()const{return error_;}
    void reset(){client_.reset();retry_={};error_.clear();}
    bool load(const std::string& pairing,const std::string& model,const std::function<bool()>&cancelled){
        reset();
        try{
            model_=synapse_relay::modelDigest(std::filesystem::u8path(model));
            client_=std::make_unique<synapse_relay::Client>(synapse_relay::Pairing::load(std::filesystem::u8path(pairing)),std::chrono::milliseconds(2000),cancelled);
            return true;
        }catch(const std::exception&e){error_=e.what();return false;}
    }
    bool estimate(const uint8_t*rgb,uint32_t w,uint32_t h,uint32_t steps,std::vector<uint8_t>&gray){
        if(!ready()||!rgb||w<8||h<8||w>synapse_relay::maxSide||h>synapse_relay::maxSide||w%8||h%8||steps>10){
            error_="Invalid mobile TEED geometry or pairing";return false;
        }
        if(Clock::now()<retry_)return false;
        try{
            client_->teed(rgb,size_t(w)*h*3,w,h,steps,model_,gray);
            error_.clear();return true;
        }catch(const std::exception&e){error_=e.what();retry_=Clock::now()+std::chrono::milliseconds(500);return false;}
    }
};
}
