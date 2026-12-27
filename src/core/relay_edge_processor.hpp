#pragma once
#include "../interop/synapse_relay_client.hpp"
#include <memory>
#include <functional>
namespace lll {
// Remote backend uses the RGB -> GRAY contract for TEED and PiDiNet.
// Caller owns one instance on the preprocessor worker; never touch the render lane.
class RelayEdgeProcessor {
    using Clock=std::chrono::steady_clock;
    std::unique_ptr<synapse_relay::Client> client_;
    synapse_relay::Digest model_{};
    std::string error_;
    uint32_t op_=2;
    Clock::time_point retry_{},discovered_{};
public:
    bool ready()const{return bool(client_);}
    const std::string& last_error()const{return error_;}
    void reset(){client_.reset();retry_={};discovered_={};error_.clear();}
    bool load(const std::string& pairing,const std::string& model,const std::function<bool()>&cancelled,uint32_t op=2){
        reset();
        try{
            if(op!=2&&op!=3)throw std::runtime_error("Unsupported relay edge task");op_=op;
            model_=synapse_relay::modelDigest(std::filesystem::u8path(model));
            client_=std::make_unique<synapse_relay::Client>(synapse_relay::Pairing::load(std::filesystem::u8path(pairing)),std::chrono::milliseconds(2000),cancelled);
            return true;
        }catch(const std::exception&e){error_=e.what();return false;}
    }
    bool estimate(const uint8_t*rgb,uint32_t w,uint32_t h,uint32_t steps,std::vector<uint8_t>&gray){
        if(!ready()||!rgb||w<8||h<8||w>synapse_relay::maxSide||h>synapse_relay::maxSide||w%8||h%8||steps>(op_==2?10:1)){
            error_="Invalid mobile edge geometry or pairing";return false;
        }
        if(Clock::now()<retry_)return false;
        try{
            // This processor is owned by the preprocessor worker, never the
            // OBS render callback. Lazy discovery both checks the exact model
            // capability and negotiates persistent TLS on capable gateways.
            // Refresh periodically (including after idle/reconnect) without
            // requiring op4; legacy gateways remain valid one-shot peers.
            const auto now=Clock::now();
            if(discovered_==Clock::time_point{}||now-discovered_>=std::chrono::seconds(10)){
                auto info=client_->discoverInfo();
                const auto task=op_==2?"sight.teed.rgb8.v1":"sight.pidinet.rgb8.v1";
                if(!info.hasCapability(task,model_))throw std::runtime_error("Mobile edge task/model unavailable");
                discovered_=Clock::now();
            }
            client_->edge(op_,rgb,size_t(w)*h*3,w,h,steps,model_,gray);
            error_.clear();return true;
        }catch(const std::exception&e){error_=e.what();discovered_={};retry_=Clock::now()+std::chrono::milliseconds(500);return false;}
    }
};
}
