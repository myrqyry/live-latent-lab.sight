#pragma once
#include "onnx_depth_processor.hpp"
#include <filesystem>
#include <functional>
#ifdef SIGHT_HAVE_DA3_WORKER
#include "da3_client.hpp"
#include <obs-module.h>
#endif

namespace lll {
/* Backend is selected only by the explicit model path. V2 retains its own
 * provider policy; an unavailable or failed DA3 worker never selects it. */
class DepthBackend {
    OnnxDepthProcessor onnx_;
#ifdef SIGHT_HAVE_DA3_WORKER
    Da3Client da3_;
#endif
    bool native_=false;
    std::string error_;
public:
    using Cancel=std::function<bool()>;
    bool load(const std::string& path,const Cancel& cancel={}){
        release_native();
        error_.clear();
        native_=std::filesystem::path(path).extension()==".gguf";
        if(!native_)return onnx_.load(path);
        onnx_.load("");
#ifdef SIGHT_HAVE_DA3_WORKER
        const char* binary=obs_get_module_binary_path(obs_current_module());
        if(!binary||!*binary){error_="DA3 module path unavailable";return false;}
        const auto worker=std::filesystem::path(binary).parent_path()/"sight-da3-worker";
        return da3_.load(worker.string(),path,cancel);
#else
        (void)cancel;
        error_="Native DA3 worker not included in this build";
        return false;
#endif
    }
    bool ready()const{return native_?native_ready():onnx_.ready();}
    bool estimate(const uint8_t* rgb,uint32_t w,uint32_t h,std::vector<uint8_t>& mask,const Cancel& cancel={}){
        if(!native_)return onnx_.estimate(rgb,w,h,mask);
#ifdef SIGHT_HAVE_DA3_WORKER
        return da3_.estimate(rgb,w,h,mask,cancel);
#else
        (void)cancel;
        return false;
#endif
    }
    const char* configured_provider()const{return native_?(native_ready()?"DA3 CUDA / ggml":nullptr):onnx_.configured_provider();}
    const std::string& last_error()const{
#ifdef SIGHT_HAVE_DA3_WORKER
        if(native_&&error_.empty())return da3_.last_error();
#endif
        return native_?error_:onnx_.last_error();
    }
    bool uses_da3()const{return native_;}
    bool native_ready()const{
#ifdef SIGHT_HAVE_DA3_WORKER
        return native_&&da3_.ready();
#else
        return false;
#endif
    }
    void release_native(){
#ifdef SIGHT_HAVE_DA3_WORKER
        if(native_)da3_.close();
#endif
    }
};
}
