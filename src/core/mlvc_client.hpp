#pragma once
// Worker-thread-only client. Shares the actual libmlvc wire definition,
// not its runtime, with the OBS host. Paths must come from trusted local config.
#include "core/neural_render_process.hpp"
#include "tools/live-worker/protocol.hpp"
#include <cstring>
#include <array>
#include <algorithm>
#include <filesystem>
#include <span>
namespace sight::mlvc {
struct Result {
    mlvc_live::Reply info{};
    std::vector<uint8_t> nv12;
};
struct TensorSnapshot {
    mlvc_live::TensorHeader header{};
    std::vector<uint8_t> bytes;
};
struct TensorResult : Result {
    std::vector<TensorSnapshot> tensors;
};
// Strict ordered, typed, dense CHW snapshots. No unchecked casts or
// allocations from tensor dimensions; size/shape must fit actual bytes.
inline bool parse_tensors(std::span<const uint8_t> data,std::vector<TensorSnapshot>& out,uint32_t mask=0){
    out.clear();
    uint32_t count=0;
    if(data.size()<sizeof(count)||data.size()>mlvc_live::max_tensor_reply)return false;
    std::memcpy(&count,data.data(),sizeof(count));data=data.subspan(sizeof(count));
    if(!mask)mask=mlvc_live::all_tensors;
    if(mask>mlvc_live::all_tensors||count!=uint32_t(std::popcount(mask)))return false;
    std::vector<TensorSnapshot> parsed;
    for(uint32_t kind=1;kind<=mlvc_live::tensor_count;++kind){
        if(!(mask&(1u<<(kind-1))))continue;
        using namespace mlvc_live;
        TensorHeader h{};
        if(data.size()<sizeof(h))return false;
        std::memcpy(&h,data.data(),sizeof(h));data=data.subspan(sizeof(h));
        const uint32_t dtype=(kind==ReferenceIn||kind==ReferenceOut)?Float16:Int32;
        const uint32_t channels=kind==Hyperlatent?48:kind==Residual0||kind==Residual1?24:kind==ShiftedQ?1:96;
        if(h.kind!=kind||h.dtype!=dtype||h.channels!=channels||!h.height||!h.width||
           h.height>128||h.width>128||(kind==ShiftedQ&&(h.height!=1||h.width!=1))||
           uint64_t(h.channels)*h.height*h.width*(dtype==Int32?4:2)!=h.bytes||h.bytes>data.size())return false;
        if(dtype==Float16)for(size_t i=0;i<h.bytes;i+=2){
            const auto bits=uint16_t(data[i])|(uint16_t(data[i+1])<<8);
            if((bits&0x7c00)==0x7c00)return false;
        }
        parsed.push_back({h,{data.begin(),data.begin()+h.bytes}});
        data=data.subspan(h.bytes);
    }
    if(!data.empty())return false;
    auto same_shape=[&](uint32_t a,uint32_t b){
        if(!(mask&(1u<<(a-1)))||!(mask&(1u<<(b-1))))return true;
        const auto&x=parsed[std::popcount(mask&((1u<<(a-1))-1))].header;
        const auto&y=parsed[std::popcount(mask&((1u<<(b-1))-1))].header;
        return x.channels==y.channels&&x.height==y.height&&x.width==y.width;
    };
    if(!same_shape(2,3)||!same_shape(4,5))return false;
    out=std::move(parsed);return true;
}
// Opaque native access unit; its bytes are not raw image tensors.
struct Packet {
    mlvc_live::Reply info{};
    uint32_t qp=0;
    std::vector<uint8_t> bytes;
};
class Client {
    nr::Process process_;
    bool active_=false;
    std::vector<uint8_t> request_,response_;
    template<class Cancel>
    bool split_exchange(const mlvc_live::Request& r,std::span<const uint8_t> data,
                        mlvc_live::Reply& info,std::vector<uint8_t>& output,int timeout_ms,Cancel cancelled,uint32_t packet_bytes=0){
        info={};output.clear();
        auto fail=[&](){close();return false;};
        if(!active_)return false;
        const bool enc=r.magic==mlvc_live::encode_magic;
        const bool replace=r.magic==mlvc_live::replace_magic;
        const bool tensors=r.magic==mlvc_live::tensor_magic||replace;
        const auto raw_size=mlvc_live::payload_size(r.width,r.height);
        if((!enc&&!tensors&&r.magic!=mlvc_live::decode_magic)||!r.epoch||!r.sequence||r.qp>51||!raw_size||
           !r.payload||data.size()!=r.payload||timeout_ms<=0||cancelled()||
           (enc?r.payload!=raw_size:r.payload>mlvc_live::max_packet_bytes+
                (replace?mlvc_live::max_replacement_bytes+sizeof(uint32_t)+sizeof(mlvc_live::TensorHeader):0))||
           (replace&&(!packet_bytes||packet_bytes>mlvc_live::max_packet_bytes)))return fail();
        try{
            request_.resize(sizeof(r)+data.size());
            std::memcpy(request_.data(),&r,sizeof(r));
            std::memcpy(request_.data()+sizeof(r),data.data(),data.size());
            mlvc_live::Reply reply{};
            auto body=[&](const auto& header)->std::optional<size_t>{
                std::memcpy(&reply,header.data(),sizeof(reply));
                if(reply.magic!=r.magic||reply.epoch!=r.epoch||reply.sequence!=r.sequence||
                   reply.width!=r.width||reply.height!=r.height||reply.frame_type>2||
                   !reply.elapsed_us||!reply.encoded_bytes||reply.encoded_bytes>mlvc_live::max_packet_bytes||
                   (enc?reply.payload!=reply.encoded_bytes:
                       ((tensors?(reply.payload<=raw_size||reply.payload>mlvc_live::max_tensor_reply):reply.payload!=raw_size)||reply.encoded_bytes!=(replace?packet_bytes:r.payload))))return std::nullopt;
                return reply.payload;
            };
            if(!process_.exchange_framed(request_,response_,timeout_ms,cancelled,sizeof(reply),body)||cancelled())return fail();
            output.assign(response_.begin()+sizeof(reply),response_.end());info=reply;
            return true;
        }catch(...){return fail();}
    }
public:
    bool active()const{return active_;}
    pid_t pid()const noexcept{return process_.pid();}
    void close(){active_=false;process_.close();}
    bool start(const std::string& worker,const std::string& bundle){
        close();
        std::error_code ec;
        if(!std::filesystem::path(worker).is_absolute()||
           !std::filesystem::path(bundle).is_absolute()||
           !std::filesystem::is_regular_file(worker,ec)||ec||
           !std::filesystem::is_directory(bundle,ec)||ec)return false;
        return active_=process_.start({worker,bundle});
    }
    template<class Cancel>
    bool encode(const mlvc_live::Request& r,std::span<const uint8_t> raw,Packet& out,int timeout_ms,Cancel cancelled){
        out.info={};out.bytes.clear();out.qp=0;
        if(r.magic!=mlvc_live::encode_magic){close();return false;}
        if(!split_exchange(r,raw,out.info,out.bytes,timeout_ms,cancelled))return false;
        out.qp=r.qp;return true;
    }
    template<class Cancel>
    bool decode(const Packet& packet,uint32_t epoch,uint32_t sequence,mlvc_live::Latent edit,
                Result& out,int timeout_ms,Cancel cancelled){
        out.info={};out.nv12.clear();
        if(packet.info.magic!=mlvc_live::encode_magic||packet.bytes.empty()||
           packet.bytes.size()>mlvc_live::max_packet_bytes||
           packet.bytes.size()!=packet.info.encoded_bytes||packet.info.payload!=packet.bytes.size()||
           !mlvc_live::valid_latent(edit)){close();return false;}
        const mlvc_live::Request r{mlvc_live::decode_magic,epoch,sequence,packet.info.width,packet.info.height,
            packet.qp,mlvc_live::pack_latent(edit),0,uint32_t(packet.bytes.size())};
        if(!split_exchange(r,packet.bytes,out.info,out.nv12,timeout_ms,cancelled))return false;
        if(out.info.frame_type!=packet.info.frame_type||out.info.frame_index!=packet.info.frame_index||
           out.info.reference_index!=packet.info.reference_index){
            out.info={};out.nv12.clear();close();return false;
        }
        return true;
    }
    template<class Cancel>
    bool decode_tensors(const Packet& packet,uint32_t epoch,uint32_t sequence,mlvc_live::Latent edit,
                        TensorResult& out,int timeout_ms,Cancel cancelled,uint32_t mask=0){
        out={};
        auto fail=[&](){out={};close();return false;};
        if(packet.info.magic!=mlvc_live::encode_magic||packet.bytes.empty()||
           packet.bytes.size()>mlvc_live::max_packet_bytes||packet.bytes.size()!=packet.info.encoded_bytes||
           packet.info.payload!=packet.bytes.size()||!mlvc_live::valid_latent(edit)||mask>mlvc_live::all_tensors)return fail();
        const mlvc_live::Request r{mlvc_live::tensor_magic,epoch,sequence,packet.info.width,packet.info.height,
            packet.qp,mlvc_live::pack_latent(edit),mask,uint32_t(packet.bytes.size())};
        std::vector<uint8_t> body;
        if(!split_exchange(r,packet.bytes,out.info,body,timeout_ms,cancelled))return fail();
        try{
            const auto raw=mlvc_live::payload_size(r.width,r.height);
            if(out.info.frame_type!=packet.info.frame_type||out.info.frame_index!=packet.info.frame_index||
               out.info.reference_index!=packet.info.reference_index||body.size()<=raw||
               !parse_tensors(std::span<const uint8_t>(body).subspan(raw),out.tensors,mask)||cancelled())return fail();
            out.nv12.assign(body.begin(),body.begin()+raw);
            return true;
        }catch(...){return fail();}
    }
    // Replace one residual on an already initialized independent decoder.
    // IDRs and dirty-to-normal transitions remain controlled by the worker.
    template<class Cancel>
    bool replace_residual(const Packet& packet,uint32_t epoch,uint32_t sequence,const TensorSnapshot& tensor,
                          TensorResult& out,int timeout_ms,Cancel cancelled){
        using namespace mlvc_live;
        out={};
        auto fail=[&](){out={};close();return false;};
        const auto& h=tensor.header;
        if(packet.info.magic!=encode_magic||packet.info.frame_type==0||packet.bytes.empty()||
           packet.bytes.size()>max_packet_bytes||packet.bytes.size()!=packet.info.encoded_bytes||
           packet.info.payload!=packet.bytes.size()||(h.kind!=Residual0&&h.kind!=Residual1)||
           h.dtype!=Int32||h.channels!=24||!h.height||!h.width||h.height>128||h.width>128||
           uint64_t(h.channels)*h.height*h.width*4!=h.bytes||h.bytes>max_replacement_bytes||
           h.bytes!=tensor.bytes.size()||cancelled())return fail();
        try{
            uint32_t n=uint32_t(packet.bytes.size());
            std::vector<uint8_t> payload(sizeof(n)+n+sizeof(h)+h.bytes);
            std::memcpy(payload.data(),&n,sizeof(n));
            std::memcpy(payload.data()+sizeof(n),packet.bytes.data(),n);
            std::memcpy(payload.data()+sizeof(n)+n,&h,sizeof(h));
            std::memcpy(payload.data()+sizeof(n)+n+sizeof(h),tensor.bytes.data(),h.bytes);
            const Request r{replace_magic,epoch,sequence,packet.info.width,packet.info.height,
                packet.qp,0,0,uint32_t(payload.size())};
            std::vector<uint8_t> body;
            if(!split_exchange(r,payload,out.info,body,timeout_ms,cancelled,n))return fail();
            const auto raw=payload_size(r.width,r.height);
            if(out.info.frame_type!=packet.info.frame_type||out.info.frame_index!=packet.info.frame_index||
               out.info.reference_index!=packet.info.reference_index||body.size()<=raw||
               !parse_tensors(std::span<const uint8_t>(body).subspan(raw),out.tensors)||cancelled())return fail();
            out.nv12.assign(body.begin(),body.begin()+raw);
            return true;
        }catch(...){return fail();}
    }
    template<class Cancel>
    bool frame(const mlvc_live::Request& r,std::span<const uint8_t> nv12,
               Result& out,int timeout_ms,Cancel cancelled){
        out.info={};out.nv12.clear();
        auto fail=[&](){close();return false;};
        if(!active_)return false;
        if((r.magic!=mlvc_live::magic&&r.magic!=mlvc_live::latent_magic)||!r.epoch||!r.sequence||r.qp>51||
           !r.payload||r.payload!=mlvc_live::payload_size(r.width,r.height)||
           nv12.size()!=r.payload||timeout_ms<=0||cancelled())return fail();
        try{
            request_.resize(sizeof(r)+nv12.size());
            std::memcpy(request_.data(),&r,sizeof(r));
            std::memcpy(request_.data()+sizeof(r),nv12.data(),nv12.size());
            if(!process_.exchange(request_,response_,timeout_ms,cancelled,
                                  sizeof(mlvc_live::Reply)+nv12.size())||cancelled())return fail();
            mlvc_live::Reply reply{};
            std::memcpy(&reply,response_.data(),sizeof(reply));
            if(reply.magic!=r.magic||reply.epoch!=r.epoch||reply.sequence!=r.sequence||
               reply.width!=r.width||reply.height!=r.height||reply.payload!=r.payload||
               reply.frame_type>2||!reply.elapsed_us||
               ((reply.encoded_bytes==0)!=(mlvc_live::base_flags(r.flags)==mlvc_live::FREEZE)))return fail();
            out.nv12.assign(response_.begin()+sizeof(reply),response_.end());
            out.info=reply;
            return true;
        }catch(...){return fail();}
    }
};
}
