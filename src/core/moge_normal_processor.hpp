#pragma once
#include "moge_normal_map.hpp"
#include "litert_runtime.hpp"
#include "common/gpu-init-admission.hpp"
#include "common/initialization-guard.hpp"
#include <openssl/evp.h>
#include <array>
#include <fstream>
#include <memory>
#include <filesystem>

namespace sight {
class MogeNormalProcessor {
    lll::LiteRtRuntime runtime_;
    std::string path_,error_;
    std::vector<float> input_;
    std::vector<std::vector<float>> output_;
    std::filesystem::file_time_type stamp_{};
    bool ready_=false;
    static bool verified(const std::string& path) {
        constexpr uintmax_t bytes=70700032;
        constexpr char hash[]="5fad202c564646d43ee9b5c448e84c42a14dd909b46b78c6ae6f0f1b8534d6b4";
        std::error_code ec;
        if(std::filesystem::file_size(path,ec)!=bytes||ec)return false;
        std::ifstream stream(path,std::ios::binary);
        if(!stream)return false;
        std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),&EVP_MD_CTX_free);
        if(!ctx||EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)!=1)return false;
        std::array<char,65536> buffer{};
        while(stream.read(buffer.data(),buffer.size())||stream.gcount()){
            if(EVP_DigestUpdate(ctx.get(),buffer.data(),size_t(stream.gcount()))!=1)return false;
        }
        if(!stream.eof())return false;
        std::array<unsigned char,32> digest{};unsigned count=0;
        if(EVP_DigestFinal_ex(ctx.get(),digest.data(),&count)!=1||count!=digest.size())return false;
        std::string hex;
        for(auto b:digest){hex+="0123456789abcdef"[b>>4];hex+="0123456789abcdef"[b&15];}
        return hex==hash;
    }
    bool fail(std::string error){error_=std::move(error);ready_=false;runtime_.shutdown();return false;}
public:
    const std::string& last_error()const{return error_;}
    bool ready()const{return ready_;}
    bool load(const std::string& path,const std::filesystem::path& guard_dir){
        runtime_.shutdown();ready_=false;error_.clear();
        std::error_code ec;
        const auto stamp=std::filesystem::last_write_time(path,ec);
        if(ec||!verified(path))return fail("Expected the qualified MoGe-2 ViT-S FP16 TFLite file (exact SHA256)");
        if(std::filesystem::last_write_time(path,ec)!=stamp||ec)return fail("MoGe model changed during verification");
        lll_gpu_init::Lease admission;
        const auto admitted=admission.try_acquire();
        if(admitted!=lll_gpu_init::Admission::acquired)return fail(lll_gpu_init::error(admitted));
        initialization::InitGuard guard;
        std::string identity="litert-2.3.0/gpu/moge2-fp16/v1;";
        if(!initialization::append_identity(identity,path))return fail("MoGe model identity unavailable");
        if(!guard.begin(guard_dir,identity,error_,"moge2-gpu-","MoGe-2 GPU"))return fail(error_);
        if(!runtime_.initialize())return fail(runtime_.last_error());
        input_.assign(size_t(moge_edge)*moge_edge*3,.5f);
        if(!runtime_.run_multi(path,lll::LiteRtDevice::Gpu,input_,output_,{false}))return fail(runtime_.last_error());
        constexpr size_t n=size_t(moge_edge)*moge_edge;
        if(output_.size()!=4||output_[0].size()!=n*3||output_[1].size()!=1||
           output_[2].size()!=n*3||output_[3].size()!=n)return fail("Unexpected MoGe output contract");
        path_=path;stamp_=stamp;ready_=true;return true;
    }
    bool estimate(const std::vector<uint8_t>& rgba,uint32_t w,uint32_t h,std::vector<uint8_t>& output){
        if(!ready_||!w||!h||w>8192||h>8192||rgba.size()!=size_t(w)*h*4)return false;
        std::error_code ec;
        if(std::filesystem::last_write_time(path_,ec)!=stamp_||ec||
           std::filesystem::file_size(path_,ec)!=70700032||ec)return fail("MoGe model changed; switch Off/back or change model path to verify");
        try {
            cv::Mat resized;
            cv::resize(cv::Mat(int(h),int(w),CV_8UC4,const_cast<uint8_t*>(rgba.data())),
                       resized,cv::Size(moge_edge,moge_edge),0,0,cv::INTER_LINEAR);
            constexpr size_t n=size_t(moge_edge)*moge_edge;
            for(size_t i=0;i<n;++i)for(size_t c=0;c<3;++c)input_[c*n+i]=resized.data[4*i+c]/255.f;
            if(!runtime_.run_multi(path_,lll::LiteRtDevice::Gpu,input_,output_,{false}))return fail(runtime_.last_error());
            if(!moge_normal_map(output_,rgba,w,h,output))return fail("Invalid MoGe normal or confidence output");
            return true;
        }catch(const std::exception& e){return fail(e.what());}
    }
};
}
